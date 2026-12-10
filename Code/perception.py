"""Perception: where is the opening of the window we fly to next?

One detector for every leg of the race, built on our Project 4 gap finder
(fit_wall: plane fit -> segment: "holes behind the plane inside the board's
hull" -> furthest: the hole with the largest inscribed circle), but fed the
metric depth image P5 gives us instead of the inverse depth (rho) we had to
recover from SEA-RAFT optical flow in P4. ApertureFinder.find() does:

  1-2. Take the depth image (every step-th pixel, ~160 px wide) and turn each
       pixel into a 3-D world point with the camera model and the drone's pose.
  3.   Keep the points near where we expect the window (the map, or our own
       earlier estimate): a box around the prior, so a board further down the
       course is not picked up. Floor points are dropped.
  4.   RANSAC a near-vertical plane through them (P4's fit_wall): the board.
       Board pixels = the plane's inliers.
  5.   Hull = the filled convex hull of the board pixels: the board's outline,
       its holes included.
  6.   Holes = pixels inside the hull that see something well BEHIND the board
       plane, or nothing at all (4.0 m), or are very dark (P4's segment).
  6b.  Not the space under the board: the windows stand on two poles in the
       board's plane, so the hull reaches down them and the floor seen between
       them looks like a hole too. A hole with no board under it (unless the
       image frame cuts it there), with a flyable hole straight above it, or
       whose top is far below the prior centre is dropped.
  7.   Distance transform of the holes: each pixel's distance to the nearest
       non-hole pixel. Its maximum in a hole is the centre of the hole's
       largest inscribed circle.
  8.   The hole whose circle is biggest in metres is the one we fly through:
       the square opening of a racing window, the big hole of the unknown
       window (P4's furthest: the gap the drone fits). Under MIN_RADIUS_M:
       nothing to fly through.
  8b.  Enough of the hole in view: one the image frame cuts must still show
       SEEN_MIN of its square, and one cut along both axes (a corner) is no
       detection. Under SEEN_FRAC it is a partial view: the plane fitted on the
       thin strip of board left is poor, so its normal is flagged as unusable.
  9.   The circle centre's pixel ray meets the board plane at the opening's
       centre in the world; the plane's normal is the direction to fly through.

Nothing here depends on texture, so the same code works on the printed fronts,
the unknown window, and the white backs on the run back, which our P3 network
never saw.

Conventions (the starter's): camera frame x right, y down, z forward; world
z up; pixel (i, j) covers [i, i + 1) x [j, j + 1), so its centre is
(i + 0.5, j + 0.5); depth is metres along the camera axis. find() takes the
camera's full pose (cam_R, cam_pos): the racer passes its estimate of the
drone's roll and pitch (policy.TiltEstimate). Without it the camera is level
(yaw only), as in the starter's camera_to_world().
"""
import math

import numpy as np

import imgops

FOV_X_DEG = 60.656255852364644          # fixed: the drone camera's field of view (as in policy.py)
EMPTY_M = 3.9                           # depth >= this: nothing there (the renderer fills 4.0)
FLOOR_Z_M = 0.15                        # world points lower than this are floor
PLANE_TOL_M = 0.04                      # board inlier distance from the plane
BEHIND_M = 0.20                         # a hole pixel sees this far behind the board, or more
MAX_TILT = 0.30                         # |normal z| above this is not an upright board
RANSAC_ITERS = 120                      # random planes tried
MAX_POINTS = 2500                       # RANSAC works on at most this many points
DARK_V = 0.13                           # max(R, G, B) below this counts as dark (see step 6)
MIN_RADIUS_M = 0.10                     # the drone, props included, needs this inscribed radius
CLIP_MAX = 0.03                         # a hole edge cut by the image frame over more than this
                                        # fraction: the hole's extent along that axis is unknown
RECT_FILL = 0.88                        # a cut hole filling at least this much of its bounding box
                                        # is a rectangle (racing opening: >= 0.92 cut, in the sim; the
                                        # unknown window's hole: <= 0.84): only then is the uncut axis kept
SEEN_MIN = 0.40                         # a hole the frame cuts along one axis must show at least this
                                        # much of its square: visible extent along the cut axis over the
                                        # extent along the uncut one (metres on the board). Both axes cut
                                        # (a corner of the opening): no detection. The unknown window,
                                        # irregular and wider than tall, is refused whenever it is cut anyway
SEEN_FRAC = 0.65                        # ... and under this much it is a partial view: a strip of the
                                        # opening, on a thin strip of board, whose plane is poor (7 deg off
                                        # in HITL test_2): its position is used, its normal is not
CROP_FRAC = 0.15                        # clip test: crop this much more of the hole on the cut side
CROP_TOL_M = 0.02                       # ... and an axis whose centroid then moves more than this
                                        # (at the board) is not trusted either


HULL_CUT = 0.03                         # a hole meeting the hull's edge over more than this fraction of
                                        # its bounding box's perimeter was cut by the hull, not the board

# The space under a board (step 6b). The real windows stand on two poles: they lie in
# the board's plane, so the hull runs down them and the floor seen between them is a
# "hole" under the plate, often with a bigger inscribed circle than the opening.
BELOW_M = 0.30                          # an opening has board within this far below it (its bottom bar)
BELOW_MIN_PX = 4                        # ... at least this many board pixels in its middle band
UNDER_PRIOR_M = 0.36                    # a hole whose top is this far below the prior centre or more
                                        # is under the board (racing window: opening bottom 0.235 m
                                        # below the centre, the gap between the poles 0.455 m)


# --------------------------------------------------------------------------- #
# Camera geometry
# --------------------------------------------------------------------------- #
def camera_matrix(width, height, fov_x_deg=FOV_X_DEG):
    """Pinhole intrinsics: the same model as the starter's camera_matrix() in
    policy.py (square pixels, principal point at the image centre)."""
    f = 0.5 * width / math.tan(math.radians(fov_x_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def cam_to_world_rot(yaw):
    """Rotation camera -> world for a level camera at this yaw. Its columns are
    the camera's x (right), y (down) and z (forward) axes in the world: the
    same transform as the starter's camera_to_world(), as a matrix so that a
    whole image of points can be rotated at once."""
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = np.array([c, s, 0.0])
    left = np.array([-s, c, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return np.stack([-left, -up, fwd], axis=1)


def roll_aligned(x, y, R):
    """Image points (x right, y down) turned by the camera's roll (R: camera ->
    world), so that world up points straight up the image: a board's edges are
    then (near) aligned with the axes. Level camera: unchanged. Returns (x', y')."""
    up = np.asarray(R, float).T @ np.array([0.0, 0.0, 1.0])  # world up, camera frame
    phi = math.atan2(up[0], -up[1])                           # its image direction (0: straight up)
    c, s = math.cos(phi), math.sin(phi)
    x, y = np.asarray(x, float), np.asarray(y, float)
    return c * x + s * y, -s * x + c * y


# --------------------------------------------------------------------------- #
# The detector
# --------------------------------------------------------------------------- #
class ApertureFinder:
    """Finds the flyable opening of one window board in an RGB-D frame."""

    def __init__(self, step=None, seed=0):
        self.step = step                    # work on every step-th pixel; None: ~160 px wide
        self.rng = np.random.default_rng(seed)   # RANSAC samples (seeded: repeatable runs)
        self._grid = None                   # cached rays for the current image size
        self.last = None                    # intermediates of the last successful find()
        # (cam_pos (3,), cam_R (3, 3) camera -> world) for the NEXT find(), set by a
        # sim that knows the camera's full attitude (rl_race_env). find() uses and
        # clears it; None: the level camera at the drone's position and yaw.
        self.camera_pose = None

    def _rays(self, h, w):
        """Camera rays of the subsampled pixels, scaled to unit depth (z = 1),
        so that ray * depth is the point in the camera frame. Cached per image
        size. Returns (rays (h', w', 3), u, v, K)."""
        key = (h, w)
        if self._grid is None or self._grid[0] != key:
            K = camera_matrix(w, h)
            s = self._s = int(self.step or max(1, round(w / 160.0)))
            v, u = np.mgrid[0:h:s, 0:w:s].astype(float)
            x = (u + 0.5 - K[0, 2]) / K[0, 0]                   # pixel centres
            y = (v + 0.5 - K[1, 2]) / K[1, 1]
            self._grid = (key, np.stack([x, y, np.ones_like(x)], -1), u, v, K)
        return self._grid[1:]

    # ------------------------------------------------------------------ #
    def find(self, depth_m, position, yaw, prior_centre, prior_normal,
             gate_along=0.6, gate_side=1.0, gate_up=0.9, rgb=None, dark_is_hole=True,
             cam_R=None, cam_pos=None):
        """One frame -> detection dict, or None.

        depth_m, rgb      the camera images (H, W) and (H, W, 3)
        position, yaw     the drone's pose when they were taken
        prior_centre, prior_normal
                          where we expect the opening (world, metres) and the
                          direction we will fly through it
        gate_*            how far (m) from the prior a board point may be along
                          the normal, sideways, and up/down (step 3)
        dark_is_hole      treat very dark pixels inside the board as opening (step 6)
        cam_R, cam_pos    the camera's own pose (camera -> world rotation in the
                          x right / y down / z forward basis, and position) when
                          it is not level at the drone's centre, e.g. a body-fixed
                          camera that rolls and pitches with the drone. Default:
                          self.camera_pose if set, else level at position and yaw.

        The dict: "centre" and "centroid" (world points of the opening: circle
        centre and hole centroid), "normal" (unit, along the flight),
        "radius_m" (inscribed circle), "range_m" (camera depth of the centre),
        "clip" (fraction of the hole's top, bottom, left, right edges cut by the
        image frame), "seen" (how much of the hole is in view, see
        _seen_frac; under SEEN_MIN there is no detection), "normal_ok"
        (seen >= SEEN_FRAC: the plane is fitted on enough board to steer by;
        otherwise use the position only), "touches_edge",
        "n_holes", "inliers", and for the FPV
        video "mask" (H, W) and "corners" (the circle as pixel points).
        """
        # ---- 1-2. depth -> world points ------------------------------------------
        depth = np.asarray(depth_m, np.float32)
        H, W = depth.shape
        rays, U, V, K = self._rays(H, W)
        s = self._s
        d = depth[::s, ::s]                                     # subsampled depth
        h, w = d.shape
        if cam_R is None and self.camera_pose is not None:
            cam_pos, cam_R = self.camera_pose
        self.camera_pose = None                                 # one frame only
        if cam_R is None:
            R = cam_to_world_rot(yaw)                           # level camera
            p0 = np.asarray(position, float).reshape(3)         # camera = drone centre
        else:
            R = np.asarray(cam_R, float).reshape(3, 3)
            p0 = np.asarray(position if cam_pos is None else cam_pos, float).reshape(3)
        pc = rays * d[..., None]                                # camera frame
        P = pc @ R.T + p0                                       # world, (h, w, 3)

        # ---- 3. keep the points near the prior -----------------------------------
        c = np.asarray(prior_centre, float)
        n = np.asarray(prior_normal, float).copy()
        n[2] = 0.0                                              # boards stand upright
        n /= max(np.linalg.norm(n), 1e-9)
        side = np.array([-n[1], n[0], 0.0])                     # along the board, horizontal
        rel = P - c
        a = rel @ n                                             # along the normal
        b = rel @ side                                          # sideways
        z = rel[..., 2]                                         # up / down
        valid = (d > 0.08) & (d < EMPTY_M) & (P[..., 2] > FLOOR_Z_M)
        cand = valid & (np.abs(a) < gate_along) & (np.abs(b) < gate_side) & (np.abs(z) < gate_up)
        if cand.sum() < 60:
            return None                                         # nothing there to fit

        # ---- 4. RANSAC a near-vertical plane: the board ------------------------------
        pts = P[cand]
        if len(pts) > MAX_POINTS:
            pts = pts[self.rng.choice(len(pts), MAX_POINTS, replace=False)]
        # All RANSAC_ITERS planes at once: three distinct points per plane, drawn
        # uniformly (i1 skips i0; i2 skips both), then every plane's inliers counted
        # in one (points x planes) product instead of one small numpy call per plane.
        npts = len(pts)
        i0 = self.rng.integers(0, npts, RANSAC_ITERS)
        i1 = self.rng.integers(0, npts - 1, RANSAC_ITERS)
        i1 += i1 >= i0
        lo, hi = np.minimum(i0, i1), np.maximum(i0, i1)
        i2 = self.rng.integers(0, npts - 2, RANSAC_ITERS)
        i2 += i2 >= lo
        i2 += i2 >= hi
        q0 = pts[i0]
        nn = np.cross(pts[i1] - q0, pts[i2] - q0)               # (iters, 3) plane normals
        ln = np.sqrt((nn * nn).sum(1))
        ok = ln >= 1e-9                                         # not three points in a line
        nn[ok] /= ln[ok, None]
        ok &= np.abs(nn[:, 2]) <= MAX_TILT                      # floor-like: not a board
        dd = -(nn * q0).sum(1)                                  # plane: nn . x + dd = 0
        # [x 1] @ [nn dd]^T in float32 (the depth image's own precision; ~1 um at
        # these ranges against a 4 cm tolerance): about twice as fast as float64
        ph = np.ones((npts, 4), np.float32)
        ph[:, :3] = pts
        planes = np.empty((4, RANSAC_ITERS), np.float32)
        planes[:3] = nn.T
        planes[3] = dd
        cnt = (np.abs(ph @ planes) < PLANE_TOL_M).sum(0)
        cnt[~ok] = 0
        j = int(np.argmax(cnt))                                 # the first plane with the most
        best_n, best_d, best_cnt = nn[j], float(dd[j]), int(cnt[j])
        if best_cnt < 40:
            return None
        inl = pts[np.abs(pts @ best_n + best_d) < PLANE_TOL_M]
        cen = inl.mean(0)
        _, _, vt = np.linalg.svd(inl - cen, full_matrices=False)  # least-squares refit to all inliers
        pn = vt[2]                                              # smallest spread = the normal
        if abs(pn[2]) > MAX_TILT:
            pn = best_n
        if pn @ n < 0:
            pn = -pn                                            # point along the flight
        pd = -pn @ cen

        # board pixels = inliers near the prior. Specks (other objects that happen to
        # touch the plane) are dropped: only pieces of a useful size are kept.
        dist = P @ pn + pd
        board = valid & (np.abs(dist) < PLANE_TOL_M) & cand
        if board.sum() < 40:
            return None
        nb, lab = imgops.label(board)
        if nb > 1:
            sizes = np.bincount(lab.ravel())[1:]
            keep = np.flatnonzero(sizes >= max(8, 0.05 * sizes.max())) + 1
            board = np.isin(lab, keep)

        # ---- 5. the board's outline, holes included ---------------------------------
        hull = imgops.hull_fill(board)

        # ---- 6. holes: inside the hull, behind the plane ----------------------------
        # the camera depth the board plane would have along each pixel's ray: a
        # pixel that sees further than that (by BEHIND_M) looks through the board
        ray_w = rays @ R.T                                      # world direction at unit camera depth
        denom = ray_w @ pn
        with np.errstate(divide="ignore", invalid="ignore"):
            t_plane = -(p0 @ pn + pd) / denom                   # camera depth of the plane
        ok_plane = np.isfinite(t_plane) & (t_plane > 0.05)      # the ray meets the plane in front
        behind = (d >= EMPTY_M) | (d > t_plane + BEHIND_M)
        if dark_is_hole and rgb is not None:
            # The splat fills parts of some openings (mostly seen from behind) with
            # black floaters at the board's own depth: the depth test alone then
            # sees only part of the hole. The boards are white or printed, never
            # black, so very dark pixels inside the hull are taken as opening too.
            g = np.asarray(rgb, np.float32)[::s, ::s].max(axis=-1)
            dark = imgops.open_mask(g < DARK_V, 1)
            behind |= dark
            board &= ~dark
        through = ~board & behind & ok_plane
        holes = imgops.open_mask(hull & through, 1)             # remove specks and slivers
        nh, hl = imgops.label(holes)                            # one label per hole
        if nh == 0:
            return None

        # ---- 7-8. the biggest inscribed circle, in metres -----------------------------
        dt = imgops.distance(holes)                             # px to the nearest non-hole pixel
        f_sub = K[0, 0] / s                                     # focal length at this scale
        cands = []
        for k in range(1, nh + 1):
            m = hl == k
            if m.sum() < 6:
                continue
            dk = np.where(m, dt, 0.0)
            j = int(np.argmax(dk))                              # this hole's circle centre
            vy, ux = divmod(j, w)
            r_px = float(dk[vy, ux])
            r_m = r_px * float(t_plane[vy, ux]) / f_sub         # pixels -> metres at the board
            cands.append((r_m, vy, ux, k, r_px))

        # ---- 6b. not the space under the board -----------------------------------------
        under = self._under_board(cands, hl, board, through, ok_plane, p0, t_plane, ray_w, pn, c[2])
        best = None
        for cd in cands:
            if cd[3] not in under and (best is None or cd[0] > best[0]):
                best = cd
        if best is None:
            return None
        r_m, vy, ux, k, r_px = best
        mask = hl == k
        # A board lies all the way round its hole, so a whole hole never reaches the
        # hull's edge. It does when a corner of the board is out of the image: the hull
        # of what is left runs diagonally across the hole, which then looks like a
        # smaller, uncut hole with its centre off towards the frame. Take everything
        # seen through the board there instead: it runs on to the image's edge, and
        # the clip test below then knows the hole is cut.
        ys, xs = np.nonzero(mask)
        perim = 2.0 * (xs.max() - xs.min() + ys.max() - ys.min() + 2)
        if (imgops.dilate(mask, 1) & ~hull).sum() > HULL_CUT * perim:
            _, tl = imgops.label(imgops.open_mask(through, 1))
            ids = np.bincount(tl[mask], minlength=2)
            ids[0] = 0
            if ids.any():
                mask = tl == int(np.argmax(ids))
                dk = np.where(mask, imgops.distance(mask), 0.0)
                vy, ux = divmod(int(np.argmax(dk)), w)
                r_px = float(dk[vy, ux])
                r_m = r_px * float(t_plane[vy, ux]) / f_sub
        if r_m < MIN_RADIUS_M:
            return None                                         # nothing the drone fits through

        # ---- 9. the opening's centre on the plane -------------------------------------
        # A racing window's hole is a square: its centroid is more stable than
        # the circle centre. For irregular holes the circle centre is the safe
        # point. Use the circle centre, moved to the centroid when the two agree
        # (square-ish holes).
        ys, xs = np.nonzero(mask)
        cy, cx = ys.mean(), xs.mean()
        if math.hypot(cy - vy, cx - ux) < 0.35 * r_px:
            vy_c, ux_c = cy, cx
        else:
            vy_c, ux_c = float(vy), float(ux)
        u_full = ux_c * s + 0.5 * s                             # back to full-resolution pixels
        v_full = vy_c * s + 0.5 * s
        ray = np.array([(u_full - K[0, 2]) / K[0, 0], (v_full - K[1, 2]) / K[1, 1], 1.0])
        rw = R @ ray
        t = -(p0 @ pn + pd) / (rw @ pn)                         # ray-plane intersection
        if not np.isfinite(t) or t <= 0:
            return None
        centre_w = p0 + t * rw
        # the hole's centroid on the plane: unbiased along an axis the frame
        # does not cut, used by the policy when the hole is clipped
        ray_c = np.array([(cx * s + 0.5 * s - K[0, 2]) / K[0, 0], (cy * s + 0.5 * s - K[1, 2]) / K[1, 1], 1.0])
        rwc = R @ ray_c
        centroid_w = p0 + (-(p0 @ pn + pd) / (rwc @ pn)) * rwc
        touches = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        # how much of each of the hole's edges the image frame cuts off: a sliver
        # is harmless, a large one-sided cut biases the centre towards the
        # visible part (the policy's locate() decides what to keep)
        bw, bh = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
        clip = (mask[0].sum() / bw, mask[-1].sum() / bw,        # top, bottom
                mask[:, 0].sum() / bh, mask[:, -1].sum() / bh)  # left, right
        seen = self._seen_frac(mask, clip, ok_plane, p0, t_plane, ray_w, pn)
        if seen < SEEN_MIN:
            return None                                         # a thin strip or a corner of the opening
        trust, axes = self._clip_trust(mask, clip, ys, xs, cy, cx, float(t_plane[vy, ux]) / f_sub,
                                       p0, R, K, s, pn, pd, centroid_w)

        # full-resolution mask for the FPV video, and the circle as points
        mask_full = np.repeat(np.repeat(mask, s, 0), s, 1)[:H, :W]
        if mask_full.shape != (H, W):
            mask_full = np.pad(mask_full, ((0, H - mask_full.shape[0]), (0, W - mask_full.shape[1])))
        ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        circ = np.stack([ux * s + 0.5 * s + r_px * s * np.cos(ang),
                         vy * s + 0.5 * s + r_px * s * np.sin(ang)], 1)
        pts_draw = np.vstack([circ, [[u_full, v_full]]])        # 16 circle points + the centre
        # intermediate masks, kept for figures / debugging (references only, no copies)
        self.last = {"cand": cand, "board": board, "hull": hull, "holes": holes, "under": under,
                     "dist": dt, "chosen": mask, "step": s, "circle": (ux, vy, r_px)}
        return {"centre": centre_w, "centroid": centroid_w, "normal": pn, "radius_m": r_m, "range_m": float(t),
                "touches_edge": touches, "clip": clip, "trust": trust, "axes": axes, "seen": seen,
                "normal_ok": seen >= SEEN_FRAC,
                "n_holes": int(nh), "inliers": int(best_cnt),
                "mask": mask_full, "corners": pts_draw}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _under_board(cands, hl, board, through, ok_plane, p0, t_plane, ray_w, pn, prior_z):
        """Labels of the holes that are the space under the board, not an opening.

        The windows stand on poles in the board's own plane, so the board's hull
        reaches down them, and the floor seen between them (behind the plane)
        looks like a hole under the plate. Every pixel is put on the board plane
        (along-board coordinate b, height z) and a hole is rejected when
          * open below: no board under the middle of its bottom within BELOW_M
            (an opening has the plate's bottom bar there), unless the image frame
            cuts it off at the bottom, where the bar may just be out of view.
            The cut is judged on everything seen through the board connected to
            the hole: a board corner out of the image cuts the hole with the
            hull's edge (see step 8), and what is seen through it then runs on to
            the frame; between the poles it ends where the floor meets the plane;
          * another flyable hole sits straight above it (the opening, with the
            bar between them);
          * its top is UNDER_PRIOR_M or more below the prior centre: what is left
            when the image frame cuts the gap off at the bottom and the opening
            above is out of view.
        """
        if not cands:
            return set()
        Xp = p0 + np.where(ok_plane, t_plane, 0.0)[..., None] * ray_w   # each pixel's ray on the plane
        side = np.cross([0.0, 0.0, 1.0], pn)
        side /= max(np.linalg.norm(side), 1e-9)                         # along the board, horizontal
        bq, zq = Xp @ side, Xp[..., 2]
        h, w = hl.shape
        edge = np.zeros((h, w), bool)
        edge[0] = edge[-1] = True
        edge[:, 0] = edge[:, -1] = True
        info = {}
        for r_m, _, _, k, _ in cands:
            m = (hl == k) & ok_plane
            if m.sum() < 6:
                continue
            bm, zm = bq[m], zq[m]
            b_lo, b_hi = np.quantile(bm, [0.25, 0.75])
            info[k] = (r_m, b_lo, b_hi, float(zm.min()), float(zm.max()), bm, zm, m)
        under = set()
        tl = None
        for k, (r_m, b_lo, b_hi, z_bot, z_top, bm, zm, m) in info.items():
            if z_top < prior_z - UNDER_PRIOR_M:
                under.add(k)
                continue
            band = ok_plane & (bq >= b_lo) & (bq <= b_hi)
            below = int((board & band & (zq < z_bot + 0.02) & (zq > z_bot - BELOW_M)).sum())
            if below < BELOW_MIN_PX:
                if tl is None:
                    _, tl = imgops.label(imgops.open_mask(through, 1))
                ids = np.bincount(tl[m], minlength=2)
                ids[0] = 0
                mx = m | (tl == int(np.argmax(ids))) if ids.any() else m
                mx &= ok_plane
                zx = zq[mx]
                low = zx <= zx.min() + 0.2 * (zx.max() - zx.min()) + 0.02   # its bottom part
                if not edge[mx][low].any():
                    under.add(k)
                    continue
            for j, (r_j, _, _, _, _, bm_j, zm_j, _) in info.items():
                if j == k or r_j < MIN_RADIUS_M:
                    continue
                over = (bm_j >= b_lo) & (bm_j <= b_hi)
                if over.sum() >= 3 and zm_j[over].min() > z_top - 0.02:
                    under.add(k)                                    # the opening is above it
                    break
        return under

    # ------------------------------------------------------------------ #
    @staticmethod
    def _seen_frac(mask, clip, ok_plane, p0, t_plane, ray_w, pn):
        """How much of a hole the image frame leaves in view, as a fraction of a
        square: 1 when no side is cut (by more than CLIP_MAX), 0 when both image
        axes are (only a corner of the opening is in view), otherwise the hole's
        extent along the cut axis over its extent along the uncut one, in metres
        on the board plane (horizontal along the board, and height): a racing
        opening is square, so this is the share of its width (or height) seen."""
        top, bottom, left, right = (c > CLIP_MAX for c in clip)
        cut_u, cut_v = left or right, top or bottom
        if not (cut_u or cut_v):
            return 1.0
        if cut_u and cut_v:
            return 0.0
        m = mask & ok_plane
        X = p0 + t_plane[m][:, None] * ray_w[m]                 # the hole's pixels on the plane
        side = np.cross([0.0, 0.0, 1.0], pn)
        side /= max(np.linalg.norm(side), 1e-9)
        ext_b, ext_z = float(np.ptp(X @ side)), float(np.ptp(X[:, 2]))
        cut_ext, other = (ext_b, ext_z) if cut_u else (ext_z, ext_b)
        return min(1.0, cut_ext / max(other, 1e-9))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _clip_trust(mask, clip, ys, xs, cy, cx, m_per_px, p0, R, K, s, pn, pd, centroid_w):
        """Which image axes of the hole's position the frame leaves trustworthy.

        Returns trust (u_ok, v_ok): u is the image's horizontal axis, v its vertical;
        and axes (au, av): the world directions on the board plane that +u and +v
        move along at the centroid (unit), so the policy can keep only the trusted
        components whatever the camera's roll or the viewing angle.

        An axis the frame cuts (on either side, by more than CLIP_MAX) is not
        trusted: the hole's extent along it is unknown, even when cut on both sides.
        Cutting one axis biases the OTHER axis too when the hole is irregular
        (the unknown window: cutting its top moves its centroid sideways), and
        the hidden part's shape is unknown. So the uncut axis is kept only when
          * the visible hole is a rectangle (fills >= RECT_FILL of its bounding
            box), whose centroid the cut does not move sideways, and
          * cutting CROP_FRAC more of it on the cut side(s) moves its centroid by
            at most CROP_TOL_M along that axis (a check on the rectangle test).
        """
        top, bottom, left, right = (c > CLIP_MAX for c in clip)
        cut_v, cut_u = top or bottom, left or right
        u_ok, v_ok = not cut_u, not cut_v
        if cut_u or cut_v:
            # fill of the bounding box aligned with the board, not the image: a rolled
            # camera turns the opening in the image, and a turned square fills only
            # ~cos/(1 + sin) of an upright box. Turn the pixels back by the roll
            # (the image direction of world up, at the image centre)
            fill = len(ys) / float(np.prod([np.ptp(a) + 1 for a in roll_aligned(xs, ys, R)]))
            if fill < RECT_FILL:
                u_ok = v_ok = False

        def recrop(keep):
            if keep.sum() < 6:
                return None
            return ys[keep].mean(), xs[keep].mean()

        if cut_v and u_ok:
            m = max(1, int(round(CROP_FRAC * (ys.max() - ys.min() + 1))))
            keep = np.ones(len(ys), bool)
            if top:
                keep &= ys >= ys.min() + m
            if bottom:
                keep &= ys <= ys.max() - m
            c2 = recrop(keep)
            u_ok = c2 is not None and abs(c2[1] - cx) * m_per_px <= CROP_TOL_M
        if cut_u and v_ok:
            m = max(1, int(round(CROP_FRAC * (xs.max() - xs.min() + 1))))
            keep = np.ones(len(xs), bool)
            if left:
                keep &= xs >= xs.min() + m
            if right:
                keep &= xs <= xs.max() - m
            c2 = recrop(keep)
            v_ok = c2 is not None and abs(c2[0] - cy) * m_per_px <= CROP_TOL_M

        # the board-plane directions of +u and +v at the centroid: back-project the
        # pixels one step right and one step down and difference them on the plane
        def on_plane(uu, vv):
            rw = R @ np.array([(uu * s + 0.5 * s - K[0, 2]) / K[0, 0],
                               (vv * s + 0.5 * s - K[1, 2]) / K[1, 1], 1.0])
            return p0 + (-(p0 @ pn + pd) / (rw @ pn)) * rw
        au, av = on_plane(cx + 1.0, cy) - centroid_w, on_plane(cx, cy + 1.0) - centroid_w
        au /= max(np.linalg.norm(au), 1e-12)
        av /= max(np.linalg.norm(av), 1e-12)
        return (bool(u_ok), bool(v_ok)), (au, av)
