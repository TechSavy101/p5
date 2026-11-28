#!/usr/bin/env python3
"""Writes a scene's course.json: the race, as it is scored.

    python3 tools/make_course.py                  # scene/ in this pack
    python3 tools/make_course.py --scene PATH     # any scene bundle

The race is the scene's windows in the order of task.json's "course", then the
run back: the unknown window and the racing windows again, in reverse order,
each with its direction flipped, and last the finish line across the course
just in front of the start. Every entry says which stage it belongs to.

course.json is in the same format as gates.json, so the course monitor scores
it the same way in Wrapper.py and on the drone (ros_node --gates course.json):
a window counts when the drone's centre crosses its opening in its direction,
and only the next one in the list can count.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from splat_hitl.bundle import SceneBundle
from splat_hitl.commands import Limits

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

#: the finish line: this far in front of the start, this wide, and as tall as
#: the altitude the stack allows
FINISH_AHEAD_M = 0.25
FINISH_WIDTH_M = 1.5

STAGES = {"1": "racing windows", "2": "unknown window", "3": "run back"}
POINTS = {"takeoff": 10, "1": 30, "2": 25, "3": 35}


def _entry(g, name, stage, kind, flip=False):
    n = -g.normal if flip else g.normal
    return {"name": name, "stage": stage, "kind": kind,
            "centre": [round(float(x), 6) for x in g.centre],
            "normal": [round(float(x), 6) for x in n],
            "up": [round(float(x), 6) for x in g.up],
            "width_m": round(float(g.width_m), 4), "height_m": round(float(g.height_m), 4)}


def build(bundle):
    """The scored race for a scene, as a dict ready for json.dump."""
    task = bundle.task()
    gates = {g.name: g for g in bundle.gates().gates}
    order = list(task["course"])
    missing = [n for n in order if n not in gates]
    if missing:
        raise ValueError("task.json's course names %s, which gates.json does not have"
                         % ", ".join(missing))
    kinds = ["unknown" if n == "window" else "racing" for n in order]
    if kinds.count("unknown") != 1 or kinds[-1] != "unknown":
        raise ValueError("expected the racing windows first and the unknown window "
                         "last, got %s" % order)

    out = []
    for n, k in zip(order, kinds):                                   # stages 1 and 2
        out.append(_entry(gates[n], n, 1 if k == "racing" else 2, k))
    for n, k in zip(reversed(order), reversed(kinds)):               # stage 3
        out.append(_entry(gates[n], n + "_back", 3, k, flip=True))

    sf = task["scene_frame"]
    start = np.asarray(sf["start_position_m"], float)
    yaw = float(sf["start_yaw_rad"])
    ahead = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    lim = Limits()
    z_mid = 0.5 * (lim.min_altitude_m + lim.max_altitude_m)
    centre = start + FINISH_AHEAD_M * ahead
    centre[2] = z_mid
    up = np.mean([g.up for g in gates.values()], axis=0)
    out.append({"name": "finish", "stage": 3, "kind": "finish",
                "centre": [round(float(x), 6) for x in centre],
                "normal": [round(float(x), 6) for x in -ahead],
                "up": [round(float(x), 6) for x in up / np.linalg.norm(up)],
                "width_m": FINISH_WIDTH_M,
                "height_m": round(lim.max_altitude_m - lim.min_altitude_m, 4)})

    return {
        "_comment": ("The race as it is scored, in scene metres (our scenes are stored in "
                     "Vicon metres), in the order it is flown. A window counts when the "
                     "drone's centre crosses its opening in the direction of its normal, "
                     "and only the next one in this list can count. Stage 1: the racing "
                     "windows. Stage 2: the unknown window; its opening here is the "
                     "largest rectangle that fits inside the hole. Stage 3: the run back, "
                     "the same windows in reverse, each _back entry flipped, then the "
                     "finish line %.2f m in front of the start, %.1f m wide. Written by "
                     "tools/make_course.py from gates.json and task.json."
                     % (FINISH_AHEAD_M, FINISH_WIDTH_M)),
        "scene": bundle.name,
        "stages": STAGES,
        "points": POINTS,
        "gates": out,
    }


def write(scene_dir, out_path=None):
    b = SceneBundle.load(scene_dir)
    course = build(b)
    out_path = out_path or os.path.join(scene_dir, "course.json")
    with open(out_path, "w") as fh:
        json.dump(course, fh, indent=2)
        fh.write("\n")
    return out_path, course


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=os.path.join(PACK, "scene"))
    ap.add_argument("--out", default=None, help="default <scene>/course.json")
    a = ap.parse_args(argv)
    try:
        path, course = write(a.scene, a.out)
    except (ValueError, KeyError) as e:
        sys.exit("cannot build the course for %s: %s" % (a.scene, e))
    print("wrote %s" % path)
    for i, g in enumerate(course["gates"]):
        print("  %d  stage %s  %-12s  centre (%.2f, %.2f, %.2f) m, %.2f x %.2f m"
              % (i, g["stage"], g["name"], g["centre"][0], g["centre"][1], g["centre"][2],
                 g["width_m"], g["height_m"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
