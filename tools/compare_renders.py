#!/usr/bin/env python3
"""What perception is handed in training, both ways, at the same poses: MJX depth
(train_racer.py's default) and the per-world splat (train_racer.py --splat).

    python3 tools/compare_renders.py --backend cpu                 # 3 worlds, seed 0
    python3 tools/compare_renders.py --backend gpu --worlds 8 --shift 0.3 --yaw 20

Builds a P5CourseEnv with random layouts, as RaceVecEnv does, and for every world
looks from the start and from 1 m in front of each window, facing it. At each
pose it renders
    mjx     depth by MJX ray casting (crazyflow_env.render_depth), no RGB,
    splat   RGB + depth from the splat with that world's boards moved
            (splat_worlds.SplatWorlds), as RaceVecEnv(images="splat") does,
both at the contract's size, then runs perception's ApertureFinder on each with
the training map as its prior, as FinalRacer does, and measures how far the
opening it finds is from where the world really put it.

Writes to --out (default runs/compare_renders/seed<N>/):
    world_W.png      one row per pose: mjx depth | splat RGB | splat depth |
                     |splat - mjx| depth (black 0 m .. white >= 0.5 m). The
                     finder's opening is drawn in green on each depth image.
    compare.json     per pose: finder result and centre error for both, and
                     depth agreement on the pixels where both see something.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PACK, "Code"))

from crazyflow_env import P5CourseEnv, PerturbConfig     # noqa: E402
from fpv import depth_colour, write_png                  # noqa: E402
from perception import ApertureFinder                    # noqa: E402
from splat_worlds import SplatWorlds, load_sensor        # noqa: E402

FAR = 3.9                                                # "sees something": closer than this


def views(race):
    """(name, leg or None, position, yaw): the start, then 1 m before each window."""
    out = [("start", None, np.asarray(race.start, float), float(race.start_yaw_rad))]
    for leg in race.legs:
        if leg.back or leg.kind == "finish":
            continue
        n = np.asarray(leg.normal, float)
        out.append((leg.name, leg, np.asarray(leg.centre, float) - n, math.atan2(n[1], n[0])))
    return out


def find(finder, depth, rgb, p, yaw, prior, truth):
    """ApertureFinder on one image -> summary dict, and its drawing points."""
    det = finder.find(depth, p, yaw, prior.centre, prior.normal, rgb=rgb)
    if det is None:
        return {"found": False}, None
    err = float(np.linalg.norm(np.asarray(det["centre"]) - truth.centre))
    ang = math.degrees(math.acos(float(np.clip(abs(np.dot(det["normal"], truth.normal)), -1, 1))))
    return ({"found": True, "centre_error_m": round(err, 3), "normal_error_deg": round(ang, 1),
             "radius_m": round(float(det["radius_m"]), 3), "n_holes": det["n_holes"]},
            det.get("corners"))


def draw(img, pts, colour=(0, 255, 0)):
    if pts is None:
        return img
    h, w = img.shape[:2]
    for u, v in np.asarray(pts, float).reshape(-1, 2):
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu, vv = int(round(u)) + du, int(round(v)) + dv
                if 0 <= uu < w and 0 <= vv < h:
                    img[vv, uu] = colour
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=float, default=PerturbConfig.shift_m, help="window move, m")
    ap.add_argument("--dz", type=float, default=PerturbConfig.dz_m, help="window height change, m")
    ap.add_argument("--yaw", type=float, default=PerturbConfig.yaw_deg, help="window turn, deg")
    ap.add_argument("--backend", choices=("auto", "gpu", "cpu"), default="auto")
    ap.add_argument("--contract", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out = a.out or os.path.join(PACK, "runs", "compare_renders", "seed%d" % a.seed)
    os.makedirs(out, exist_ok=True)
    sensor, cpath = load_sensor(a.contract)
    perturb = PerturbConfig(shift_m=a.shift, dz_m=a.dz, yaw_deg=a.yaw)
    env = P5CourseEnv(n_worlds=a.worlds, seed=a.seed, perturb=perturb, depth_width=sensor.width)
    env.reset(seed=a.seed)
    if env.depth_wh != (sensor.width, sensor.height):
        sys.exit("MJX depth is %s, the contract %s" % (env.depth_wh, (sensor.width, sensor.height)))
    sw = SplatWorlds(env, sensor=sensor, backend=a.backend)
    print("contract : %s (%d x %d)" % (cpath, sensor.width, sensor.height))
    print(sw.describe())
    prior = {l.name: l for l in env.base.legs}               # the training map: perception's prior

    report = []
    for w in range(a.worlds):
        lay = env.layouts[w]
        sw.set_layout(w, lay)
        print("world %d: %s" % (w, ", ".join("%s %.2f m %+.0f deg" % (n, d[0], d[2])
                                            for n, d in lay.deltas.items())))
        rows = []
        for name, leg, p, yaw in views(lay.race):
            t0 = time.perf_counter()
            d_mjx = env.render_depth(w, position=p, yaw=yaw).astype(np.float32)
            t_mjx = time.perf_counter() - t0
            t0 = time.perf_counter()
            rgb, d_spl = sw.render(w, p, yaw)
            t_spl = time.perf_counter() - t0
            both = (d_mjx < FAR) & (d_spl < FAR)
            diff = np.abs(d_spl - d_mjx)
            row = {"world": w, "view": name, "position": p.round(3).tolist(),
                   "yaw_deg": round(math.degrees(yaw), 1),
                   "render_s": {"mjx": round(t_mjx, 3), "splat": round(t_spl, 3)},
                   "pixels_seen": {"mjx": round(float((d_mjx < FAR).mean()), 3),
                                   "splat": round(float((d_spl < FAR).mean()), 3),
                                   "both": round(float(both.mean()), 3)},
                   "depth_diff_m": ({"median": round(float(np.median(diff[both])), 3),
                                     "p90": round(float(np.percentile(diff[both], 90)), 3),
                                     "within_5cm": round(float((diff[both] < 0.05).mean()), 3)}
                                    if both.any() else None)}
            pts = {}
            if leg is not None:
                for tag, dep, col in (("mjx", d_mjx, None), ("splat", d_spl, rgb)):
                    row[tag], pts[tag] = find(ApertureFinder(), dep, col, p, yaw, prior[leg.name], leg)
            report.append(row)
            dd = row["depth_diff_m"] or {}
            print("  %-7s mjx %s | splat %s | depth |diff| median %s m, %s within 5 cm"
                  % (name,
                     _fmt(row.get("mjx")), _fmt(row.get("splat")),
                     dd.get("median", "-"), "%.0f%%" % (100 * dd["within_5cm"]) if dd else "-"))
            g = np.where(both, np.clip(diff / 0.5, 0, 1), 0.0)
            tiles = [draw(depth_colour(d_mjx), pts.get("mjx")),
                     (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8),
                     draw(depth_colour(d_spl), pts.get("splat")),
                     (np.repeat(g[..., None], 3, -1) * 255).astype(np.uint8)]
            rows.append(np.concatenate([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=255)
                                        for t in tiles], 1))
        write_png(os.path.join(out, "world_%d.png" % w), np.concatenate(rows, 0))
    with open(os.path.join(out, "compare.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    for tag in ("mjx", "splat"):
        rs = [r[tag] for r in report if tag in r]
        found = [r for r in rs if r["found"]]
        print("%-5s finder: %d / %d windows found, centre error median %s m"
              % (tag, len(found), len(rs),
                 "%.3f" % np.median([r["centre_error_m"] for r in found]) if found else "-"))
    env.close()
    print("results in %s" % out)
    return 0


def _fmt(r):
    if r is None:
        return "%-26s" % "-"
    if not r["found"]:
        return "%-26s" % "not found"
    return "%-26s" % ("found, err %.3f m %4.1f deg" % (r["centre_error_m"], r["normal_error_deg"]))


if __name__ == "__main__":
    raise SystemExit(main())
