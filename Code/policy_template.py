#!/usr/bin/env python3
"""Your P5 policy: the whole race, one leg at a time. Fill in the TODOs.

    python3 Code/Wrapper.py                                    # in the simulator
    tools/fly.py ... --policy policy_template:FinalRacer        # on the drone

act(obs, state) is called 15 times a second with

    obs.rgb          (H, W, 3) float32 in [0, 1]
    obs.depth_m      (H, W) float32, metres along the camera axis. Far walls
                     read more than 4 m; pixels where the splat has nothing
                     read 4.0
    state.t_s        seconds since the run started
    state.position_m, state.velocity_ms
                     scene metres and m/s (our scenes are stored in Vicon metres)
    state.yaw_rad    heading, counter-clockwise from +x

and returns Action("velocity", "body_flu", [vx, vy, vz], yaw_rate_rad_s=w):
m/s in the body frame (x forward, y left, z up) and a counter-clockwise yaw
rate in rad/s. The camera sits at the drone's centre, looks along body +x and
turns with it.

self.race is the training map (course_map.py): every leg of the race in order,
with where it stood in the training scene. Use it as a prior. On race day the
windows are moved and turned, so where they are must come from obs. Do not
read the race-day scene's files, or state.gate_index, state.gate_distance_m or
state.gate_bearing_rad.
"""
import math
import os

import numpy as np

from splat_hitl.commands import Action
from splat_hitl.policy import Policy

from course_map import load_map
from fpv import FpvRecorder

HERE = os.path.dirname(os.path.abspath(__file__))
FOV_X_DEG = 60.656255852364644         # fixed: the drone camera's field of view


def camera_matrix(width, height, fov_x_deg=FOV_X_DEG):
    """Pinhole intrinsics of the drone camera: square pixels, centre at the middle."""
    f = 0.5 * width / math.tan(math.radians(fov_x_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


def pixel_to_camera(u, v, depth_m, K):
    """Pixel (u, v) at depth z -> camera frame (x right, y down, z forward).

    Pixel (i, j) covers [i, i + 1) x [j, j + 1): its centre is (i + 0.5, j + 0.5).
    """
    u, v, z = (np.asarray(a, float) for a in (u, v, depth_m))
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)


def camera_to_world(p_cam, state):
    """Camera frame -> world. Uses the yaw only; roll and pitch are a few degrees."""
    p = np.asarray(p_cam, float)
    body = np.stack([p[..., 2], -p[..., 0], -p[..., 1]], axis=-1)        # FLU
    c, s = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
    world = np.stack([c * body[..., 0] - s * body[..., 1],
                      s * body[..., 0] + c * body[..., 1], body[..., 2]], axis=-1)
    return np.asarray(state.position_m, float) + world


def world_to_body(v_world, yaw_rad):
    """World velocity -> body (x forward, y left, z up)."""
    v = np.asarray(v_world, float)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_towards(point_world, state, gain=1.0, max_rate=1.0):
    """A yaw rate (rad/s) that turns the camera towards a world point."""
    d = np.asarray(point_world, float) - np.asarray(state.position_m, float)
    err = wrap_pi(math.atan2(d[1], d[0]) - state.yaw_rad)
    return float(np.clip(gain * err, -max_rate, max_rate))


class FinalRacer(Policy):
    """Your P3 detector, your P4 gap finder and your P2b controller, one leg at a time."""

    name = "p5_final_racer"
    # Once your networks are fixed at one resolution, set this to your contract's
    # PolicyContract.load("p5_contract.json").observation.sensor.fingerprint()
    # and the runtime will refuse to fly it through any other camera.
    sensor_fingerprint = None

    def __init__(self, record_fpv=True):
        ######## TODO - LOAD YOUR NETWORKS ########
        # Your P3 window detector, and whatever your P4 gap finder needs. Keep
        # the weights next to this file and load them by a path built from HERE,
        # e.g. onnxruntime.InferenceSession(os.path.join(HERE, "weights",
        # "window.onnx")). Load once, here: never inside act().
        self.net = None
        ######## END TODO ########
        self.race = load_map()          # the training map: a prior, not the truth
        self.fpv = FpvRecorder() if record_fpv else None
        self.K = None
        self.reset()

    def reset(self):
        """Called once before each run. Reset the state machine here."""
        self.leg = 0                # index into self.race.legs: what you fly through next
        self.mode = "search"
        self.target = None          # your estimate of where that leg really is

    @property
    def next_leg(self):
        """The leg you are flying to (a course_map.Leg), or None when the race is over."""
        return self.race.legs[self.leg] if self.leg < len(self.race.legs) else None

    # -- perception ----------------------------------------------------------
    def detect_window(self, rgb, depth_m):
        """Project 3: the closest racing window in the image, or None.

        Return a dict with whatever your network gives, e.g.
        {"mask": (H, W) bool, "corners": (4, 2) pixel array}; the FPV recorder
        draws "mask" and "corners" if present. On the run back you see the
        windows' unprinted side, which your P3 network has never seen.
        """
        ######## TODO - YOUR P3 DETECTOR ########
        return None
        ######## END TODO ########

    def find_gap(self, rgb, depth_m, state):
        """Project 4: the gap in the unknown window that the drone fits through, or None.

        The panel has a few smaller holes as well, too small to fly: find the one
        the drone fits through, not any dark region. Same dict as detect_window.
        """
        ######## TODO - YOUR P4 GAP FINDER ########
        return None
        ######## END TODO ########

    def locate(self, det, depth_m, state):
        """Detection + depth -> where the opening is in the world, or None."""
        ######## TODO - WHERE IS IT ########
        # Back-project its pixels with their depths (pixel_to_camera), move them
        # to the world (camera_to_world) and find the opening's centre. A plane
        # through the board's points gives the direction it faces.
        return None
        ######## END TODO ########

    # -- control -------------------------------------------------------------
    def velocity_to(self, target_world, state):
        """Your P2b position loop: a world target -> a world velocity in m/s."""
        ######## TODO - YOUR P2B CONTROLLER ########
        return np.zeros(3)
        ######## END TODO ########

    # -- the race --------------------------------------------------------------
    def act(self, obs, state) -> Action:
        if self.K is None:
            h, w = obs.depth_m.shape
            self.K = camera_matrix(w, h)

        leg = self.next_leg
        det = None
        if leg is not None and leg.kind == "racing":
            det = self.detect_window(obs.rgb, obs.depth_m)
        elif leg is not None and leg.kind == "unknown":
            det = self.find_gap(obs.rgb, obs.depth_m, state)
        seen = None if det is None else self.locate(det, obs.depth_m, state)

        v_world, yaw_rate = np.zeros(3), 0.0
        ######## TODO - THE RACE ########
        # Fly self.race.legs in order. For each leg:
        # search    look where the map says it is (leg.centre) until your
        #           perception finds it -- on race day it will have moved
        # align     face it, and move to a point in front of its opening
        # approach  fly at the opening, keeping it centred
        # through   commit: carry on until you are past it, then self.leg += 1
        # turn      after the window (stage 2), stop and turn round: the run
        #           back starts behind it, at window_back
        # finish    the last leg (kind "finish"): fly across the line in front
        #           of the start
        # done      after the finish: hover
        # Keep self.target on the leg you are flying to, and stop updating it
        # once committed. Change self.mode when a step is done.
        if self.mode == "search" and leg is not None:
            yaw_rate = yaw_towards(leg.centre, state)       # where the map says
        ######## END TODO ########

        if self.fpv is not None:
            self.fpv.add(obs.rgb, obs.depth_m,
                         mask=None if det is None else det.get("mask"),
                         points=None if det is None else det.get("corners"),
                         mode=self.mode)
        return Action("velocity", "body_flu", world_to_body(v_world, state.yaw_rad),
                      yaw_rate_rad_s=float(yaw_rate))


class HoverHere(Policy):
    """Zero velocity, camera recorded. Fly it first each session to check the loop."""

    name = "p5_hover"
    sensor_fingerprint = None

    def __init__(self):
        self.fpv = FpvRecorder()

    def act(self, obs, state) -> Action:
        self.fpv.add(obs.rgb, obs.depth_m)
        return Action("velocity", "body_flu", np.zeros(3))
