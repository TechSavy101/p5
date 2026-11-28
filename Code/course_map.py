"""The training map: the race as it was laid out in the training scene.

    from course_map import load_map
    race = load_map()
    for leg in race.legs:       # in race order: 4 windows, the run back, the finish
        print(leg.index, leg.name, leg.stage, leg.kind, leg.centre, leg.heading_rad)
    race.start, race.start_yaw_rad

Each leg is something to fly through, in order: gate_1, gate_2, gate_3 (stage 1),
the window (stage 2), then the run back (stage 3): window_back, gate_3_back,
gate_2_back, gate_1_back, which are the same windows flown the other way, and
the finish line just in front of the start. A leg's `normal` is the direction
to fly through it; `centre`, `width_m` and `height_m` describe its opening. For
the unknown window, the opening is the largest rectangle that fits inside the
hole.

The map is a prior and your flight code may read it. On race day the windows
are moved and turned, and the unknown window's hole can have another shape and
place, so where each window actually is must come from your perception.
load_map() always opens the TRAINING scene of the starter pack ($P5_PACK, else
../../p5_starter from this file): the race-day scene's files are off limits,
and so are the gate fields of `state`.
"""
import json
import math
import os
from dataclasses import dataclass
from typing import List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PACK = os.path.normpath(os.path.join(HERE, "..", "..", "p5_starter"))


@dataclass(frozen=True)
class Leg:
    index: int
    name: str              # gate_1 ... window, window_back ... gate_1_back, finish
    stage: int             # 1 racing windows, 2 unknown window, 3 run back
    kind: str              # "racing", "unknown" or "finish"
    centre: np.ndarray     # metres, Vicon frame
    normal: np.ndarray     # unit vector: the direction to fly through it
    up: np.ndarray         # unit vector, up in the opening
    width_m: float
    height_m: float

    @property
    def heading_rad(self) -> float:
        """The yaw that faces along `normal`, counter-clockwise from +x."""
        return math.atan2(float(self.normal[1]), float(self.normal[0]))

    @property
    def back(self) -> bool:
        """True on the run back, where you see the window's unprinted side."""
        return self.name.endswith("_back")

    def along(self, p) -> float:
        """Signed distance of a point through the opening's plane: < 0 before it."""
        return float(np.dot(np.asarray(p, float).reshape(3) - self.centre, self.normal))


@dataclass(frozen=True)
class RaceMap:
    legs: List[Leg]
    start: np.ndarray
    start_yaw_rad: float
    scene: str

    def stage_legs(self, stage: int) -> List[Leg]:
        return [l for l in self.legs if l.stage == stage]


def pack_dir() -> str:
    """The starter pack: $P5_PACK, else ../../p5_starter from this file."""
    p = os.environ.get("P5_PACK") or DEFAULT_PACK
    if not os.path.isfile(os.path.join(p, "scene", "course.json")):
        raise FileNotFoundError(
            "no training map at %s/scene/course.json. Keep the starter pack next to "
            "your folder, or set P5_PACK to it." % p)
    return os.path.abspath(p)


def load_map(pack: str = None) -> RaceMap:
    """The race in the training scene, in the order it is flown."""
    scene = os.path.join(pack or pack_dir(), "scene")
    with open(os.path.join(scene, "course.json")) as fh:
        course = json.load(fh)
    with open(os.path.join(scene, "task.json")) as fh:
        task = json.load(fh)
    legs = []
    for i, g in enumerate(course["gates"]):
        n = np.asarray(g["normal"], float)
        legs.append(Leg(i, g["name"], int(g["stage"]), g["kind"],
                        np.asarray(g["centre"], float), n / np.linalg.norm(n),
                        np.asarray(g.get("up", [0.0, 0.0, 1.0]), float),
                        float(g["width_m"]), float(g["height_m"])))
    sf = task["scene_frame"]
    return RaceMap(legs, np.asarray(sf["start_position_m"], float),
                   float(sf["start_yaw_rad"]), course.get("scene", ""))
