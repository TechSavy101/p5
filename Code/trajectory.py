"""Smooth paths through the windows, and a speed profile along them.

Inspired by Group3_p5, a previous year's group (the public
RBE595_Hands_On_Aerial_Robotics repo): their trajectory_generator.py fits a B-spline through waypoints with
distance-based time allocation, and their goToWaypoint() shapes the speed with
a trapezoidal profile (accelerate, cruise, decelerate, with an acceleration
cap) before the controller tracks it with velocity feedforward. Ideas adapted,
no code copied.

They plan once; our waypoints move every frame as perception refines each
window, so everything here is receding-horizon, rebuilt every tick:

  * the path is a cubic Hermite spline: a curve through given points that also
    leaves each point in a given direction (its tangent). It starts at the
    drone with the drone's current velocity as the first tangent, so
    rebuilding it every tick never puts a kink in the motion;
  * through each window (pre-point, centre, exit) the tangent is the window's
    normal, so the drone crosses square on (the waypoints come from policy.py);
  * speed = min(the cap the policy gives, the bend limit sqrt(a_lat / kappa)
    with braking for the bends ahead, the stopping limit sqrt(2 a d));
  * the velocity command points at a carrot a short arc length ahead on the
    path (pure pursuit), so the drone follows the curve without overshoot;
  * the command may change by at most a_max per second, and its acceleration
    by at most j_max per second (jerk limit): an S-curve speed profile, the
    smooth version of Group3_p5's trapezoid.
"""
import math

import numpy as np

N_PER_SEG = 20                          # samples per spline segment between two waypoints


def unit(v):
    """v scaled to length 1 (zero stays zero)."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


# --------------------------------------------------------------------------- #
# The path
# --------------------------------------------------------------------------- #
def hermite(points, tangents, n_per=N_PER_SEG):
    """Piecewise cubic Hermite through points (K, 3) with unit tangents (K, 3).

    Between two points p0 and p1 the curve is
        h00(s) p0 + h10(s) L t0 + h01(s) p1 + h11(s) L t1,   s in [0, 1)
    with the four Hermite basis polynomials below and L = |p1 - p0|. Scaling the
    tangents by the chord length L gives round, overshoot-free segments. A zero
    tangent means "use the chord" (no preferred direction). Returns the samples
    (N, 3), last point included.
    """
    P = np.asarray(points, float)
    T = np.asarray(tangents, float)
    if len(P) < 2:
        return P.copy()
    s = np.linspace(0.0, 1.0, n_per, endpoint=False)[:, None]
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1          # weight of p0
    h10 = s ** 3 - 2 * s ** 2 + s              # weight of the tangent at p0
    h01 = -2 * s ** 3 + 3 * s ** 2             # weight of p1
    h11 = s ** 3 - s ** 2                      # weight of the tangent at p1
    out = []
    for i in range(len(P) - 1):
        p0, p1 = P[i], P[i + 1]
        L = np.linalg.norm(p1 - p0)
        if L < 1e-6:
            continue                            # two waypoints on top of each other
        chord = (p1 - p0) / L
        t0 = T[i] if np.linalg.norm(T[i]) > 1e-9 else chord
        t1 = T[i + 1] if np.linalg.norm(T[i + 1]) > 1e-9 else chord
        out.append(h00 * p0 + h10 * (L * t0) + h01 * p1 + h11 * (L * t1))
    out.append(P[-1][None])
    return np.concatenate(out, 0)


class Path:
    """A sampled path: points, arc length, a point at a given arc length, and
    the speed the bends ahead allow."""

    def __init__(self, pts):
        self.pts = np.asarray(pts, float)
        d = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(d)])   # arc length at each sample
        self.length = float(self.cum[-1])

    def at(self, s):
        """The point at arc length s (clamped to the path), linearly interpolated."""
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.searchsorted(self.cum, s, side="right")) - 1
        i = min(max(i, 0), len(self.pts) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        a = 0.0 if seg < 1e-9 else (s - self.cum[i]) / seg
        return (1 - a) * self.pts[i] + a * self.pts[i + 1]

    def curvature(self):
        """(arc length, curvature) at the interior samples. Curvature kappa
        (1/m, = 1/radius) is the turn angle between two consecutive pieces
        divided by their mean length."""
        d = np.diff(self.pts, axis=0)
        ds = np.linalg.norm(d, axis=1)
        ok = ds > 1e-6
        if ok.sum() < 2:
            return np.zeros(0), np.zeros(0)
        u = d[ok] / ds[ok, None]                # unit direction of each piece
        dsk = ds[ok]
        mid = self.cum[:-1][ok] + 0.5 * dsk
        ang = np.arccos(np.clip(np.sum(u[1:] * u[:-1], 1), -1.0, 1.0))
        return mid[1:], ang / np.maximum(0.5 * (dsk[1:] + dsk[:-1]), 1e-3)

    def speed_limit(self, a_lat, a_dec, horizon=2.0):
        """The fastest speed now from which every bend in the next `horizon`
        metres can still be taken at its own limit, braking at a_dec.

        A bend of curvature kappa taken at speed v needs a sideways acceleration
        v^2 kappa, so its own limit is sqrt(a_lat / kappa). To arrive there at
        that speed from s metres away, braking at a_dec, we may go at most
        sqrt(a_lat / kappa + 2 a_dec s) now. The smallest over the path ahead
        wins: the "decelerate" side of a trapezoidal profile, computed online.
        """
        s, k = self.curvature()
        m = (s <= horizon) & (k > 1e-6)
        if not m.any():
            return float("inf")                 # straight ahead: no bend limit
        return float(np.sqrt(a_lat / k[m] + 2.0 * a_dec * s[m]).min())


def build_path(p_now, v_now, waypoints, tangents):
    """Path from the drone through the waypoints. The first tangent is the
    drone's velocity if it is moving (> 0.15 m/s), so the new path continues
    the motion; standing still, the first segment just follows its chord.
    Waypoints the drone is already past are skipped by the caller."""
    v_now = np.asarray(v_now, float)
    t0 = unit(v_now) if np.linalg.norm(v_now) > 0.15 else np.zeros(3)
    pts = [np.asarray(p_now, float)] + [np.asarray(w, float) for w in waypoints]
    tans = [t0] + [np.asarray(t, float) for t in tangents]
    return Path(hermite(pts, tans))


# --------------------------------------------------------------------------- #
# The speed along it
# --------------------------------------------------------------------------- #
class SpeedShaper:
    """Turns a path into a velocity command, once per tick: pure pursuit for the
    direction, the speed limits for the magnitude, then the acceleration (and
    jerk) caps so the command changes smoothly. Keeps the last command
    (v_prev) and its acceleration (a_prev) between ticks."""

    def __init__(self, a_max=1.2, a_lat=1.0, vz_max=0.5, j_max=None, tau=0.12):
        self.a_max = a_max          # m/s^2, acceleration cap
        self.a_lat = a_lat          # m/s^2, sideways acceleration allowed in bends
        self.vz_max = vz_max        # m/s, vertical speed cap
        self.j_max = j_max          # m/s^3; None: no jerk limit (trapezoidal profile)
        self.tau = tau              # s, how fast the acceleration chases the speed error
        self.v_prev = np.zeros(3)   # last velocity command, world m/s
        self.a_prev = np.zeros(3)   # its acceleration
        self.t_prev = None          # time of the last command

    def reset(self, v=None):
        self.v_prev = np.zeros(3) if v is None else np.asarray(v, float).copy()
        self.a_prev = np.zeros(3)
        self.t_prev = None

    def command(self, path, p_now, v_cap, t_now, stop_at_end=False, speed_now=None, v_extra=None):
        """One velocity command (world m/s) along `path`.

        v_cap        the policy's speed cap for this moment (cruise / near a window / ...)
        stop_at_end  slow down to stop at the path's end (behind the unknown window)
        v_extra      added to the command before the caps, e.g. the policy's
                     cross-track pull onto a window's axis
        """
        sp = float(np.linalg.norm(self.v_prev)) if speed_now is None else speed_now
        # pure pursuit: aim at a point further ahead the faster we go
        look = float(np.clip(0.20 + 0.35 * sp, 0.20, 0.55))
        carrot = path.at(look)
        d = unit(carrot - np.asarray(p_now, float))
        # speed: the smallest of the cap, the bend limit, the stopping limit
        v = v_cap
        v = min(v, path.speed_limit(self.a_lat, 0.8 * self.a_max))
        if stop_at_end:
            rem = max(path.length - 0.03, 0.0)
            v = min(v, math.sqrt(2.0 * 0.8 * self.a_max * rem))   # still able to stop in rem
            if path.length < 0.04:
                v = 0.0
        v_des = d * v
        if v_extra is not None:                         # e.g. cross-track correction
            v_des = v_des + np.asarray(v_extra, float)
        if abs(v_des[2]) > self.vz_max:                 # keep the direction, slow down
            v_des *= self.vz_max / abs(v_des[2])
        dt = 1.0 / 15.0 if self.t_prev is None else float(np.clip(t_now - self.t_prev, 1e-3, 0.2))
        self.t_prev = t_now
        if self.j_max is None:                          # trapezoidal: cap the acceleration only
            dv = v_des - self.v_prev
            lim = self.a_max * dt
            if np.linalg.norm(dv) > lim:
                dv *= lim / np.linalg.norm(dv)
            self.v_prev = self.v_prev + dv
            return self.v_prev.copy()
        # S-curve: the acceleration chases the speed error (time constant tau),
        # is capped at a_max, and may itself change by at most j_max per second
        a_des = (v_des - self.v_prev) / max(self.tau, dt)
        na = np.linalg.norm(a_des)
        if na > self.a_max:
            a_des *= self.a_max / na
        da = a_des - self.a_prev
        lim = self.j_max * dt
        if np.linalg.norm(da) > lim:
            da *= lim / np.linalg.norm(da)
        self.a_prev = self.a_prev + da
        self.v_prev = self.v_prev + self.a_prev * dt
        return self.v_prev.copy()
