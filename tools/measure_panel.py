#!/usr/bin/env python3
"""Measures the unknown window's real panel from the scene and writes it as boxes:
Code/unknown_panel.json, the panel crazyflow_env builds (PerturbConfig.unknown_hole
"measured", the default).

    python3 tools/measure_panel.py                  # 2 cm boxes, from the ESDF
    python3 tools/measure_panel.py --res 0.03       # coarser: fewer boxes, faster MJX rays

WHERE THE SHAPE COMES FROM
--------------------------
scene/a5_train_esdf.npy: the distance field Wrapper.py scores collisions with,
20 mm voxels, built from the same capture as the splat. On the panel's plane
(min over +-4 cm along its normal) a point is panel where the distance is under
--threshold. The splat's own Gaussians and the point cloud give the same shape
(runs/panel_model/ has them side by side); the ESDF is the smooth one, and it is
what decides a crash.

What it finds, in the board frame crazyflow_env uses for the window (origin at
gates.json's opening centre, x through, y left, z up):
  * the panel's outline (1.01 x 1.51 m by the README; measured, it sits about
    0.1 m to the left of the opening's centre);
  * its holes: every empty region inside the panel of at least --min-hole m^2,
    so the big irregular hole and the small decoy holes. Smaller ones are
    capture speckle, and empty cells on the outline are ragged edge: both are
    filled;
then rasterises the panel at --res and covers it with as few boxes as a
row-run merge gives. gates.json's opening (0.54 x 0.35 m, the largest rectangle
in the hole) is checked to lie inside the hole.

Writes Code/unknown_panel.json and runs/panel_model/measured_panel.png (the
measured panel; the boxes drawn over it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PACK, "Code"))

from splat_hitl.bundle import SceneBundle                       # noqa: E402
from crazyflow_env import P5CourseEnv, PerturbConfig            # noqa: E402
from fpv import write_png                                       # noqa: E402

FINE = 0.01                                                      # sampling step, m


def esdf_plane(esdf, centre, R0, floor_z, Y, Zf, half_thick=0.04):
    """Min distance (m) over the slab |x| <= half_thick, on the grid Y (left) x Zf (above floor)."""
    yy, zz = np.meshgrid(Y, Zf)
    d = np.full(yy.shape, np.inf)
    for x in np.arange(-half_thick, half_thick + 1e-9, FINE):
        P = centre + x * R0[:, 0] + yy[..., None] * R0[:, 1]
        P[..., 2] = floor_z + zz
        u = P / esdf.metres_per_unit
        idx = np.floor((u - esdf.origin) / esdf.voxel_size).astype(int)
        idx = np.clip(idx, 0, np.array(esdf.grid.shape) - 1)
        d = np.minimum(d, esdf.grid[idx[..., 0], idx[..., 1], idx[..., 2]] * esdf.metres_per_unit)
    return d


def row_run_boxes(solid):
    """Boxes (j0, i0, j1, i1), cells [j0, j1) x [i0, i1], covering `solid` (rows j, cols i):
    runs along each row, merged down while the run is the same."""
    nz, ny = solid.shape
    out, active = [], {}
    for j in range(nz + 1):
        runs = set()
        if j < nz:
            i = 0
            while i < ny:
                if solid[j, i]:
                    k = i
                    while k + 1 < ny and solid[j, k + 1]:
                        k += 1
                    runs.add((i, k + 1))
                    i = k + 1
                else:
                    i += 1
        for r in list(active):
            if r not in runs:
                out.append((active.pop(r), r[0], j, r[1]))
        for r in runs:
            active.setdefault(r, j)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=os.path.join(PACK, "scene"))
    ap.add_argument("--res", type=float, default=0.02, help="box grid, m")
    ap.add_argument("--threshold", type=float, default=0.010, help="ESDF distance that is panel, m")
    ap.add_argument("--min-hole", type=float, default=0.003, help="smallest real hole, m^2")
    ap.add_argument("--out", default=os.path.join(PACK, "Code", "unknown_panel.json"))
    a = ap.parse_args(argv)

    b = SceneBundle.load(a.scene)
    env = P5CourseEnv(n_worlds=1, seed=0, pack=PACK,
                      perturb=PerturbConfig(unknown_hole="random", hole_variants=1))
    leg = next(l for l in env.front if l.kind == "unknown")
    centre, R0 = leg.centre.copy(), env.train_pose[leg.name][1]
    floor_z = env.floor_z
    oz = float(centre[2] - floor_z)                              # opening centre above the floor
    env.close()

    # 1. the panel's plane, finely
    Y = np.arange(-0.90, 0.90, FINE) + FINE / 2
    Zf = np.arange(0.0, 1.95, FINE) + FINE / 2
    d = esdf_plane(b.esdf(), centre, R0, floor_z, Y, Zf)
    solid = d < a.threshold                                      # rows: z up from the floor

    # 2. the panel's outline: columns / rows mostly solid, above the legs
    body = (Zf > 0.35) & (Zf < 1.70)
    cols = np.flatnonzero(solid[body].mean(0) > 0.5)
    y0, y1 = Y[cols[0]] - FINE / 2, Y[cols[-1]] + FINE / 2
    rows = np.flatnonzero(solid[:, cols[0]:cols[-1] + 1].mean(1) > 0.5)
    rows = rows[Zf[rows] > 0.15]
    z0, z1 = Zf[rows[0]] - FINE / 2, Zf[rows[-1]] + FINE / 2

    # 3. holes inside it: big enough ones are real, the rest is speckle
    yy, zz = np.meshgrid(Y, Zf)
    inside = (yy > y0) & (yy < y1) & (zz > z0) & (zz < z1)
    lab, n = ndi.label(~solid & inside)
    holes = []
    keep = np.zeros_like(solid)
    edge = inside & ~ndi.binary_erosion(inside)                  # the outline's own cells
    for i in range(1, n + 1):
        m = lab == i
        area = m.sum() * FINE * FINE
        if (m & edge).any():                                     # a notch in the outline, not a hole
            continue
        if area >= a.min_hole:
            keep |= m
            jz, iy = np.nonzero(m)
            holes.append({"area_m2": round(float(area), 4),
                          "bbox": [round(float(Y[iy.min()] - FINE / 2), 3),
                                   round(float(Zf[jz.min()] - FINE / 2 - oz), 3),
                                   round(float(Y[iy.max()] + FINE / 2), 3),
                                   round(float(Zf[jz.max()] + FINE / 2 - oz), 3)]})
    holes.sort(key=lambda h: -h["area_m2"])
    panel_fine = inside & ~keep

    # gates.json's opening must sit in the big hole
    w, h = leg.width_m, leg.height_m
    rect = (np.abs(yy) <= w / 2) & (np.abs(zz - oz) <= h / 2)
    in_hole = float((rect & ~panel_fine).sum() / rect.sum())

    # 4. the box grid: res cells from the panel's corner, solid if mostly panel
    ny = int(round((y1 - y0) / a.res))
    nz = int(round((z1 - z0) / a.res))
    gy = y0 + (np.arange(ny) + 0.5) * a.res
    gz = z0 + (np.arange(nz) + 0.5) * a.res
    k = max(1, int(round(a.res / FINE)))
    cell = np.zeros((nz, ny), bool)
    for j in range(nz):
        for i in range(ny):
            sel = ((np.abs(yy - gy[i]) < a.res / 2) & (np.abs(zz - gz[j]) < a.res / 2))
            cell[j, i] = panel_fine[sel].mean() >= 0.5 if sel.any() else True
    boxes = [[round(y0 + i0 * a.res, 4), round(z0 + j0 * a.res - oz, 4),
              round(y0 + i1 * a.res, 4), round(z0 + j1 * a.res - oz, 4)]
             for (j0, i0, j1, i1) in row_run_boxes(cell)]

    spec = {
        "_comment": ("The unknown window's panel, measured by tools/measure_panel.py from the "
                     "scene's ESDF, for crazyflow_env (PerturbConfig.unknown_hole 'measured'). "
                     "Board frame: origin at gates.json's 'window' opening centre, y left, z up, "
                     "metres. boxes are [y0, z0, y1, z1] rectangles of panel, PLATE_T thick."),
        "scene": b.name, "source": os.path.basename(b.path("esdf")),
        "threshold_m": a.threshold, "res_m": a.res, "min_hole_m2": a.min_hole,
        "panel": [round(float(y0), 3), round(float(z0 - oz), 3),
                  round(float(y1), 3), round(float(z1 - oz), 3)],
        "panel_bottom_above_floor_m": round(float(z0), 3),
        "opening": {"width_m": w, "height_m": h, "inside_hole": round(in_hole, 3)},
        "holes": holes,
        "boxes": boxes,
    }
    with open(a.out, "w") as fh:
        json.dump(spec, fh, indent=1)
    print("panel   : y %.2f..%.2f m, z %.2f..%.2f m above the floor (%.2f x %.2f)"
          % (y0, y1, z0, z1, y1 - y0, z1 - z0))
    print("holes   : %s m^2" % ", ".join("%.4f" % h_["area_m2"] for h_ in holes))
    print("opening : %.2f x %.2f m, %.1f%% inside the big hole" % (w, h, 100 * in_hole))
    print("boxes   : %d at %.0f mm -> %s" % (len(boxes), a.res * 1000, a.out))

    # picture: measured panel (grey), boxes (outlined green), gates.json opening (red)
    os.makedirs(os.path.join(PACK, "runs", "panel_model"), exist_ok=True)
    S = 3
    img = np.where(panel_fine[::-1, :, None], 200, 40).astype(np.uint8).repeat(3, 2)
    img = img.repeat(S, 0).repeat(S, 1)
    H = img.shape[0]

    def px(yv, zv):                     # board (y, z above opening) -> pixel (u, v)
        return int(round((yv - Y[0] + FINE / 2) / FINE * S)), int(round(H - (zv + oz - Zf[0] + FINE / 2) / FINE * S))

    def rect_px(yA, zA, yB, zB, col):
        (u0, v1), (u1, v0) = px(yA, zA), px(yB, zB)
        u0, u1 = max(0, u0), min(img.shape[1] - 1, u1)
        v0, v1 = max(0, v0), min(H - 1, v1)
        img[v0:v1 + 1, [u0, u1]] = col
        img[[v0, v1], u0:u1 + 1] = col

    for (yA, zA, yB, zB) in boxes:
        rect_px(yA, zA, yB, zB, (0, 200, 0))
    rect_px(-w / 2, -h / 2, w / 2, h / 2, (255, 0, 0))
    write_png(os.path.join(PACK, "runs", "panel_model", "measured_panel.png"), img)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
