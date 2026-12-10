"""The Gaussian splat, rearranged per training world: what the camera sees in RaceVecEnv
when training with --splat.

    from splat_worlds import SplatWorlds
    sw = SplatWorlds(env)                     # env: a crazyflow_env.P5CourseEnv
    sw.set_layout(w, env.layouts[w])          # after every env.reset() of world w
    rgb, depth = sw.render(w, position_m, yaw)

P5CourseEnv moves MuJoCo boxes; the splat is a capture of the real room with the
boards baked in where they stood. Here each board's Gaussians are cut out of the
splat once, at the board's TRAINING pose, and every world gets them moved to that
world's layout:

    board  (plate or panel, posts)     x' = o + D (x - o0),  q' = D q,  D = R R0^T
    feet   (the stands' wooden blocks) the same shift and yaw, kept on the floor

Scale, colour and opacity are untouched, so a world's splat is the captured
scene with its boards where P5CourseEnv put the boxes it collides with and scores
against. tools/perturb_splat.py writes one such world to a .splat file and draws
the cut, to check it.

RENDERING: the same as Wrapper.py's.
  gpu  splat_hitl's own CleanedSplatRGBDRenderer (worker/splat_rendering.py:
       gsplat, RGB + expected depth), run in this process so each world's moved
       Gaussians can be swapped in without a file or a subprocess. The pose and
       the depth go through SplatWorkerClient's conversions (metres <-> splat
       units, the worker's camera basis, the contract's mount), so an image is
       pixel for pixel what Wrapper.py's worker returns. Needs torch, gsplat, CUDA.
  cpu  tools/splat_cpu.py (numpy, gsplat's classic mode), seconds per frame: for
       checks and smoke tests, not for training.
The camera is level at the drone's yaw, as in the MJX depth it replaces and in
tools/render_views.py. Sizes and field of view come from the contract
(p5_contract.json, else scene/policy_contract.json).

KNOWN LIMITS (see tools/perturb_splat.py for pictures)
  * Where a board stood, the capture never saw what was behind it or under its
    feet: its old spot keeps a faint mark.
  * The unknown window is moved with its REAL hole; P5CourseEnv collides with a
    random hole variant built around the same opening (gates.json's rectangle).
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
TOOLS = os.path.join(PACK, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

from splat_hitl.bundle import SceneBundle                      # noqa: E402
from splat_hitl.contract import PolicyContract                 # noqa: E402
from splat_hitl.frames import matrix_to_rpy, rpy_to_matrix     # noqa: E402
from splat_hitl.renderer import (RendererClient, WORKER_CAMERA_BASIS,   # noqa: E402
                                 WORKER_SCRIPT)

REC = 32                                                        # bytes per Gaussian in a .splat

# --------------------------------------------------------------------------- the cut
#: Extra room on the board's left (+y), by kind, for crazyflow_env's made-up panels
#: (unknown_hole "random"): they are centred on the opening, while the real panel
#: (and its stands) spans y -0.45..+0.65 m in that frame. The measured panel
#: (unknown_hole "measured", the default) has its real outline and needs none.
EXTRA_LEFT = {"racing": 0.0, "unknown": 0.15}


def _extra_left(board):
    return 0.0 if getattr(board, "measured", False) else EXTRA_LEFT.get(board.kind, 0.0)

#: the stand feet's footprint in a board's frame, measured from the a5_train splat:
#: x (along the normal) -0.25..+0.45 m, |y| up to 0.40 m (gates); the window: see EXTRA_LEFT.
FOOT = dict(back=0.30, front=0.55, side=0.15, above_floor=0.005, height=0.15)

#: board cut padding (m): along the normal, sideways and up; and what stays on the floor
CUT = dict(pad_through=0.10, pad_side=0.10, floor_clear=0.03)


def board_box(board, pad_through, pad_side):
    """The board's local AABB (lo, hi), board frame (x through, y left, z up), padded."""
    pts = []
    for c, h in list(board.boxes) + list(board.stands):
        pts += [c - h, c + h]
    pts = np.array(pts)
    pad = np.array([pad_through, pad_side, pad_side])
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    hi[1] += _extra_left(board)
    return lo, hi


def cut_masks(pos_m, boards, floor_z, cut=None, foot=None):
    """name -> (board mask, feet mask) over the Gaussians at pos_m (scene metres).

    boards: (name, Board geometry, o0, R0) at the TRAINING pose.
      * board: the MuJoCo plate/panel + stand, padded, above floor + floor_clear.
      * feet: the stand blocks' footprint, x in [-back, front], y over the
        board's width + side each way (+ EXTRA_LEFT), from above_floor over the floor (the
        floor's own Gaussians stay, so no hole opens in it) up to height.
    A Gaussian belongs to the first board that takes it.
    """
    c = {**CUT, **(cut or {})}
    f = {**FOOT, **(foot or {})}
    taken = np.zeros(len(pos_m), bool)
    out = {}
    for name, board, o0, R0 in boards:
        lo, hi = board_box(board, c["pad_through"], c["pad_side"])
        local = (pos_m - o0) @ R0                                # R0^T (x - o0), row-wise
        m = np.all((local >= lo) & (local <= hi), axis=1)
        m &= (pos_m[:, 2] >= floor_z + c["floor_clear"]) & ~taken
        taken |= m
        (_, ylo, _), (_, yhi, _) = board_box(board, 0.0, 0.0)        # its width, + EXTRA_LEFT
        feet = ((local[:, 0] >= -f["back"]) & (local[:, 0] <= f["front"])
                & (local[:, 1] >= ylo - f["side"]) & (local[:, 1] <= yhi + f["side"])
                & (pos_m[:, 2] >= floor_z + f["above_floor"])
                & (pos_m[:, 2] <= floor_z + f["height"]) & ~taken)
        taken |= feet
        out[name] = (m, feet)
    return out


def board_moves(o0, R0, o, R):
    """((D, o0, o) for the board, (Dz, o0, o_floor) for its feet): x' = o + D (x - o0)."""
    D = R @ R0.T
    yaw = math.atan2(D[1, 0], D[0, 0])                          # the floor part of the turn
    c, s = math.cos(yaw), math.sin(yaw)
    Dz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (D, o0, o), (Dz, o0, np.array([o[0], o[1], o0[2]]))


def layout_boards(env, layout=None):
    """(name, Board, (o0, R0), (o, R)) for every window of a P5CourseEnv layout
    (layout None: the training layout). The unknown window takes the pose of the
    hole variant the world shows."""
    out = []
    for leg in env.front:
        if leg.kind == "racing":
            board = env.boards[leg.name]
        else:
            board = env.variants[layout.variant if layout is not None else 0]
        pose0 = env.train_pose[leg.name]
        pose = layout.poses[board.name] if layout is not None else pose0
        out.append((leg.name, board, pose0, pose))
    return out


# --------------------------------------------------------------------------- .splat records
def read_splat(path):
    rec = np.fromfile(path, dtype=np.uint8)
    if rec.size % REC:
        raise RuntimeError("%s is not a .splat file (size not a multiple of 32)" % path)
    return rec.reshape(-1, REC)


def record_positions(rec):
    return rec[:, :12].copy().view("<f4").reshape(-1, 3).astype(np.float64)


def quat_bytes_to_wxyz(b):
    q = (b.astype(np.float64) - 128.0) / 128.0
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def wxyz_to_quat_bytes(q):
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return np.clip(np.round(q * 128.0 + 128.0), 0, 255).astype(np.uint8)


def splat_affine(tf, D, o0, o):
    """A metres-frame move x' = o + D (x - o0) as one in splat units, u' = A u + b.
    With u = s R x + t:  A = R D R^T,  b = s R (o - D o0) + t - A t."""
    R, s, t = np.asarray(tf.R, float), float(tf.scale), np.asarray(tf.t, float)
    A = R @ D @ R.T
    return A, s * R @ (o - D @ o0) + t - A @ t


def moved_records(rec, tf, masks, moves):
    """The .splat records with each group's Gaussians moved (positions and rotations)."""
    pos_u = record_positions(rec)
    q = quat_bytes_to_wxyz(rec[:, 28:32])
    for name, (m_board, m_feet) in masks.items():
        for m, (D, o0, o) in ((m_board, moves[name][0]), (m_feet, moves[name][1])):
            A, b = splat_affine(tf, D, o0, o)
            pos_u[m] = pos_u[m] @ A.T + b
            rq = Rotation.from_quat(q[m][:, [1, 2, 3, 0]])      # scipy is xyzw
            q[m] = (Rotation.from_matrix(A) * rq).as_quat()[:, [3, 0, 1, 2]]
    out = rec.copy()
    out[:, :12] = np.ascontiguousarray(pos_u, dtype="<f4").view(np.uint8).reshape(-1, 12)
    out[:, 28:32] = wxyz_to_quat_bytes(q)
    return out


def load_sensor(contract=None, scene_dir=None):
    """(sensor, path): the contract's camera; p5_contract.json, else the scene's."""
    scene_dir = scene_dir or os.path.join(PACK, "scene")
    path = contract or os.path.join(PACK, "p5_contract.json")
    if not os.path.exists(path):
        path = os.path.join(scene_dir, "policy_contract.json")
    return PolicyContract.load(path).observation.sensor, path


def gpu_available():
    try:
        import torch
        import gsplat  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# --------------------------------------------------------------------------- renderers
class _GpuSplat(RendererClient):
    """splat_hitl's CleanedSplatRGBDRenderer in this process, behind SplatWorkerClient's
    conversions. set_groups() swaps in one world's moved Gaussians."""

    def __init__(self, sensor, bundle):
        super().__init__(sensor)
        import torch
        self.torch = torch
        spec = importlib.util.spec_from_file_location("splat_rendering", WORKER_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tf = bundle.transform()
        root = os.path.abspath(bundle.root)
        # the arguments worker_command() hands the worker
        self.r = mod.CleanedSplatRGBDRenderer(
            splat_path=os.path.abspath(bundle.path("splat")),
            splat_config=os.path.join(root, "nerfstudio_config.yml"),
            transforms_json=os.path.join(root, "capture_transforms.json"),
            empty_depth_raw_m=float(sensor.depth.empty_depth_m),
            scale_to_metres=float(tf.metres_per_unit))
        self.scale_to_metres = float(self.r.scale_to_metres)
        self.means0 = self.r.means.clone()
        self.quats0 = self.r.quats.clone()
        self.backend = "gpu (gsplat %s)" % self.r.device

    def index(self, mask):
        return self.torch.as_tensor(np.flatnonzero(mask), device=self.r.device)

    def set_groups(self, groups):
        """groups: [(index tensor, A (3, 3), b (3,))] in splat units; [] = the capture."""
        T = self.torch
        means, quats = self.means0.clone(), self.quats0.clone()
        for idx, A, b in groups:
            At = T.as_tensor(A, dtype=T.float32, device=self.r.device)
            bt = T.as_tensor(b, dtype=T.float32, device=self.r.device)
            means[idx] = self.means0[idx] @ At.T + bt
            qa = T.as_tensor(Rotation.from_matrix(A).as_quat()[[3, 0, 1, 2]],
                             dtype=T.float32, device=self.r.device)
            quats[idx] = _qmul_t(T, qa, self.quats0[idx])
        self.r.means, self.r.quats = means, quats

    def render(self, position_m, body_rpy):
        """SplatWorkerClient.render, without the pipe."""
        from splat_hitl.renderer import Observation
        t0 = time.perf_counter()
        p = np.asarray(position_m, dtype=float).reshape(3) / self.scale_to_metres
        rpy = matrix_to_rpy(rpy_to_matrix(*self.camera_rpy(body_rpy)) @ WORKER_CAMERA_BASIS)
        out = self.r.render(p, np.asarray(rpy, float), image_height=int(self.sensor.height),
                            image_width=int(self.sensor.width),
                            fov_x_half_tan=math.tan(math.radians(self.sensor.fov_x_deg) / 2.0))
        depth = out["depth"].astype(float) * self.scale_to_metres
        return Observation(depth, out["rgb"], time.perf_counter() - t0, self.sensor.fingerprint())


def _qmul_t(T, a, q):
    """a (4,) * q (N, 4), both wxyz."""
    aw, ax, ay, az = a
    w, x, y, z = q.unbind(-1)
    return T.stack([aw * w - ax * x - ay * y - az * z,
                    aw * x + ax * w + ay * z - az * y,
                    aw * y - ax * z + ay * w + az * x,
                    aw * z + ax * y - ay * x + az * w], -1)


class _CpuSplat:
    """tools/cpu_renderer.CpuSplatRenderer, with one world's moved Gaussians swapped in."""

    def __init__(self, sensor, bundle):
        from cpu_renderer import CpuSplatRenderer
        self.r = CpuSplatRenderer(sensor, bundle)
        self.base = self.r.scene                                 # scene metres
        self.backend = "cpu (numpy)"

    def index(self, mask):
        return np.flatnonzero(mask)

    def set_groups(self, groups_m):
        """groups_m: [(index array, D (3, 3), o0, o)] in scene metres; [] = the capture."""
        b = self.base
        mean, cov = b.mean, b.cov
        if groups_m:
            mean, cov = b.mean.copy(), b.cov.copy()
            for idx, D, o0, o in groups_m:
                mean[idx] = o + (b.mean[idx] - o0) @ D.T
                cov[idx] = D @ b.cov[idx] @ D.T
        self.r.scene = SimpleNamespace(mean=mean, cov=cov, rgb=b.rgb, opacity=b.opacity)

    def render(self, position_m, body_rpy):
        return self.r.render(position_m, body_rpy)


# --------------------------------------------------------------------------- the worlds
class SplatWorlds:
    """One rearranged splat per world of a P5CourseEnv, rendered with Wrapper.py's renderer."""

    def __init__(self, env, sensor=None, backend: str = "auto", contract: Optional[str] = None,
                 scene_dir: Optional[str] = None, cut=None, foot=None):
        scene_dir = scene_dir or os.path.join(env.pack, "scene")
        if sensor is None:
            sensor, self.contract_path = load_sensor(contract, scene_dir)
        self.sensor = sensor
        self.bundle = SceneBundle.load(scene_dir)
        self.tf = self.bundle.transform()
        self.env = env
        if backend == "auto":
            backend = "gpu" if gpu_available() else "cpu"
        if backend == "gpu":
            self.r = _GpuSplat(sensor, self.bundle)
        elif backend == "cpu":
            self.r = _CpuSplat(sensor, self.bundle)
        else:
            raise ValueError("splat backend %r: gpu, cpu or auto" % backend)
        self.kind = backend
        # the cut: once, at the training poses
        pos_m = self.tf.point_to_vicon(record_positions(read_splat(self.bundle.path("splat"))))
        train = [(n, b, o0, R0) for n, b, (o0, R0), _ in layout_boards(env)]
        self.masks = cut_masks(pos_m, train, env.floor_z, cut, foot)
        self.idx = {n: (self.r.index(mb), self.r.index(mf)) for n, (mb, mf) in self.masks.items()}
        self.n_moved = {n: int(mb.sum() + mf.sum()) for n, (mb, mf) in self.masks.items()}
        self.groups: List[list] = [[] for _ in range(env.n_worlds)]
        self._loaded = None                                     # world whose Gaussians are in place

    def set_layout(self, w: int, layout) -> None:
        """World w now shows `layout` (a crazyflow_env.WorldLayout)."""
        g = []
        for name, _board, (o0, R0), (o, R) in layout_boards(self.env, layout):
            ib, ifeet = self.idx[name]
            for idx, (D, a0, a) in zip((ib, ifeet), board_moves(o0, R0, o, R)):
                if self.kind == "gpu":
                    A, b = splat_affine(self.tf, D, a0, a)
                    g.append((idx, A, b))
                else:
                    g.append((idx, D, a0, a))
        self.groups[w] = g
        if self._loaded == w:
            self._loaded = None

    def render(self, w: int, position_m, yaw: float, rpy=None) -> Tuple[np.ndarray, np.ndarray]:
        """World w's camera image: (rgb (H, W, 3) in [0, 1], depth (H, W) m), at a level pose,
        or at the body attitude rpy (roll, pitch, yaw; R = Rz Ry Rx) when given."""
        if self._loaded != w:
            self.r.set_groups(self.groups[w])
            self._loaded = w
        body = (0.0, 0.0, float(yaw)) if rpy is None else tuple(float(x) for x in rpy)
        o = self.r.render(np.asarray(position_m, float), body)
        return (np.asarray(o.rgb, np.float32), np.asarray(o.depth_m, np.float32))

    def describe(self) -> str:
        return "splat images: %s, %d x %d, %s moved" % (
            self.r.backend, self.sensor.width, self.sensor.height,
            ", ".join("%s %d" % kv for kv in self.n_moved.items()))
