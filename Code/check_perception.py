#!/usr/bin/env python3
"""Runs our perception on the views tools/render_views.py writes, and draws
what it found. No drone, no simulator loop: the quickest way to see whether
the detector finds every opening.

    # in the starter pack: render the default views (start + 1 m before each leg)
    python3 tools/render_views.py --cpu --out ../p5_GroupN/views
    # in our folder:
    python3 Code/check_perception.py --views views

    # your own poses: pass the same --pose list you gave render_views.py, and
    # the leg each view should find (names from scene/course.json)
    python3 Code/check_perception.py --views views --pose 1.0 0.2 0.8 -20 --leg gate_2

Writes views/check_NN.png (RGB | depth | detection) and prints, per view, the
error of the found opening against the TRAINING map (meaningful only on the
training scene, where the map is the truth).
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from course_map import load_map                  # noqa: E402
from fpv import depth_colour, write_png           # noqa: E402
from perception import ApertureFinder             # noqa: E402


def read_png(path):
    """A PNG as float RGB in [0, 1], the same as obs.rgb."""
    try:
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        return img[:, :, ::-1].astype(np.float32) / 255.0
    except ImportError:
        import matplotlib.image as mpimg
        img = mpimg.imread(path)
        return np.asarray(img[..., :3], np.float32)


def default_views(race, before_m=1.0):
    """Same poses as render_views.py's defaults: the start, then 1 m before each leg."""
    views = [(race.start, race.start_yaw_rad, race.legs[0])]
    for leg in race.legs:
        if leg.kind == "finish":
            continue
        views.append((leg.centre - before_m * leg.normal, leg.heading_rad, leg))
    return views


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", default="views")
    ap.add_argument("--pose", nargs=4, type=float, action="append",
                    metavar=("X", "Y", "Z", "YAW_DEG"))
    ap.add_argument("--leg", action="append", help="leg name per --pose")
    a = ap.parse_args(argv)

    race = load_map()
    by_name = {l.name: l for l in race.legs}
    if a.pose:
        legs = a.leg or []
        if len(legs) != len(a.pose):
            sys.exit("give one --leg per --pose")
        views = [(np.array(p[:3]), math.radians(p[3]), by_name[n]) for p, n in zip(a.pose, legs)]
    else:
        views = default_views(race)

    finder = ApertureFinder()
    for i, (pos, yaw, leg) in enumerate(views):
        # render_views.py writes view_NN.png and view_NN_depth.npy per pose
        stem = os.path.join(a.views, "view_%02d" % i)
        if not os.path.exists(stem + "_depth.npy"):
            print("%s: missing, skipped" % stem)
            continue
        depth = np.load(stem + "_depth.npy")
        rgb = read_png(stem + ".png")
        # the map's pose of the leg is the prior, as the policy uses it on the way out
        det = finder.find(depth, pos, yaw, leg.centre, leg.normal, rgb=rgb)
        rgb8 = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
        panel = rgb8.copy()
        if det is None:
            print("view %02d  %-12s  nothing found" % (i, leg.name))
        else:
            # error against the map, split into sideways and height (along the
            # normal does not matter: the drone flies along it anyway)
            e = det["centre"] - leg.centre
            side = np.cross([0.0, 0.0, 1.0], leg.normal)
            print("view %02d  %-12s  error: side %+.3f m, height %+.3f m   inscribed radius %.2f m, %d holes"
                  % (i, leg.name, float(e @ side), float(e[2]), det["radius_m"], det["n_holes"]))
            m = det["mask"]                                 # the chosen hole, green
            panel[m] = (0.5 * panel[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
            h, w = m.shape
            for u, v in det["corners"]:                     # its inscribed circle, magenta
                u, v = int(u), int(v)
                if 0 <= u < w and 0 <= v < h:
                    panel[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3] = (255, 0, 255)
        out = np.concatenate([rgb8, depth_colour(depth), panel], axis=1)
        write_png(os.path.join(a.views, "check_%02d.png" % i), out)
    print("wrote %s/check_NN.png" % a.views)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
