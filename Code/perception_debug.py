"""Record what perception sees during an eval, and draw what it found.

    rec = PerceptionRecorder(env, w)          # wraps world w's finder.find() and racer.locate()
    ... env.step(...) ...                     # every find() call is recorded
    rec.stop()                                # unwrap (e.g. when world w's episode ends)
    rec.save("runs/perc/world0")              # PNG per frame, a .gif (and .mp4 with imageio-ffmpeg),
                                              # and errors.csv: detection vs the TRUE opening

Each frame is the depth image exactly as ApertureFinder.find() received it, upscaled,
with the finder's intermediates (finder.last) drawn over it:
    blue tint      board pixels (the plane's inliers near the prior)
    white outline  the board's filled hull
    cyan outline   every hole found inside the hull
    green fill     the chosen hole
    yellow circle  its largest inscribed circle, and its centre (yellow +)
    orange dot     the chosen hole's pixel centroid
    red X          the pixel the finder used for "centre" (circle centre, or centroid
                   when the two agree): the detection's world centre projects here
    magenta dot    the racer's fused estimate after locate() (projected)
    lime + / box   the TRUE opening centre and its width x height rectangle (projected)
Text: the leg, range, inscribed radius, clip trust, accept / reject, and the errors of
the detection and of the fused estimate against the truth, in cm along the board's
horizontal (side) and vertical (up) axes and through it (normal).
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np
from PIL import Image, ImageDraw

import perception

SCALE = 8                   # upscale of the (96 x 64 MJX) depth image for drawing
TEXT_H = 92                 # px of text strip under each frame


def _project(X, p0, R, K):
    """World point -> full-resolution pixel (u, v), or None behind the camera."""
    pc = R.T @ (np.asarray(X, float) - p0)
    if pc[2] <= 1e-3:
        return None
    return K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]


def _outline(mask):
    """Boundary pixels of a boolean mask (4-neighbourhood)."""
    m = np.asarray(mask, bool)
    p = np.pad(m, 1)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~inner


def _board_err(x, leg):
    """x - true centre, in the board's (side, up, normal) axes, metres."""
    d = np.asarray(x, float) - leg.centre
    n = leg.normal / np.linalg.norm(leg.normal)
    up = leg.up / np.linalg.norm(leg.up)
    side = np.cross(up, n)                      # left when looking along the flight
    return float(d @ side), float(d @ up), float(d @ n)


class PerceptionRecorder:
    def __init__(self, env, w=0):
        self.env, self.w = env, w
        self.racer = env.racers[w]
        self.finder = self.racer.finder
        self.frames = []                        # one dict per find() call
        self._find = self.finder.find
        self._locate = self.racer.locate
        self.finder.find = self._wrapped_find
        self.racer.locate = self._wrapped_locate
        self.step_i = 0                         # set by the caller each env step (frame label)

    def stop(self):
        self.finder.find = self._find
        self.racer.locate = self._locate

    # ------------------------------------------------------------------ hooks
    def _wrapped_find(self, depth_m, position, yaw, prior_centre, prior_normal, **kw):
        # the camera pose find() will use (it consumes finder.camera_pose)
        if kw.get("cam_R") is not None:
            cam_p, cam_R = kw.get("cam_pos", position), kw["cam_R"]
        elif self.finder.camera_pose is not None:
            cam_p, cam_R = self.finder.camera_pose
        else:
            cam_p, cam_R = position, perception.cam_to_world_rot(yaw)
        self.finder.last = None
        det = self._find(depth_m, position, yaw, prior_centre, prior_normal, **kw)
        last = self.finder.last
        leg_i = self.racer.leg
        true_leg = self.env.env.layouts[self.w].race.legs[leg_i]
        self.frames.append(dict(
            step=self.step_i, t=self.env.t[self.w], leg_i=leg_i, leg=true_leg,
            depth=np.array(depth_m, np.float32, copy=True),
            cam_p=np.array(cam_p, float), cam_R=np.array(cam_R, float),
            drone_p=np.array(position, float),
            prior_c=np.array(prior_centre, float), prior_n=np.array(prior_normal, float),
            gates=(kw.get("gate_along"), kw.get("gate_side"), kw.get("gate_up")),
            det=None if det is None else {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                                          for k, v in det.items() if k not in ("mask",)},
            last=None if last is None else {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                                            for k, v in last.items()},
            accepted=None, est_c=None, est_hits=None))
        return det

    def _wrapped_locate(self, det, depth_m, state):
        out = self._locate(det, depth_m, state)
        if self.frames and self.frames[-1]["det"] is not None:
            f = self.frames[-1]
            e = self.racer.est.get(f["leg_i"])
            f["accepted"] = out is not None
            f["est_c"] = None if e is None else e.c.copy()
            f["est_hits"] = None if e is None else e.hits
        return out

    # ------------------------------------------------------------------ drawing
    def render(self, f):
        depth = f["depth"]
        H, W = depth.shape
        K = perception.camera_matrix(W, H)
        S = SCALE
        # depth -> grey (near bright), empty (>= EMPTY_M) dark blue
        g = np.clip(1.0 - depth / 4.0, 0, 1)
        rgb = np.stack([g, g, g], -1)
        rgb[depth >= perception.EMPTY_M] = (0.05, 0.05, 0.25)
        last, det = f["last"], f["det"]
        if last is not None:
            s = last["step"]

            def up(m):                                  # subsampled mask -> full-res
                return np.repeat(np.repeat(m, s, 0), s, 1)[:H, :W]
            board = up(last["board"])
            rgb[board] = 0.55 * rgb[board] + 0.45 * np.array([0.2, 0.4, 1.0])
            chosen = up(last["chosen"])
            rgb[chosen] = 0.45 * rgb[chosen] + 0.55 * np.array([0.1, 0.9, 0.2])
        img = Image.fromarray((rgb * 255).astype(np.uint8)).resize((W * S, H * S), Image.NEAREST)
        canvas = Image.new("RGB", (W * S, H * S + TEXT_H), (0, 0, 0))
        canvas.paste(img, (0, 0))
        dr = ImageDraw.Draw(canvas)

        def px(uv):                                     # full-res pixel coords -> canvas
            return uv[0] * S, uv[1] * S

        def mask_outline(m, s, colour):
            ys, xs = np.nonzero(_outline(m))
            for y, x in zip(ys, xs):
                dr.rectangle([x * s * S, y * s * S, (x + 1) * s * S - 1, (y + 1) * s * S - 1], outline=colour)

        if last is not None:
            s = last["step"]
            mask_outline(last["hull"], s, (255, 255, 255))
            mask_outline(last["holes"], s, (0, 230, 255))
            ux, vy, r_px = last["circle"]
            cu, cv = (ux + 0.5) * s * S, (vy + 0.5) * s * S
            rr = r_px * s * S
            dr.ellipse([cu - rr, cv - rr, cu + rr, cv + rr], outline=(255, 230, 0), width=2)
            dr.line([cu - 8, cv, cu + 8, cv], fill=(255, 230, 0), width=2)
            dr.line([cu, cv - 8, cu, cv + 8], fill=(255, 230, 0), width=2)
            ys, xs = np.nonzero(last["chosen"])
            ou, ov = (xs.mean() + 0.5) * s * S, (ys.mean() + 0.5) * s * S
            dr.ellipse([ou - 5, ov - 5, ou + 5, ov + 5], fill=(255, 140, 0))

        p0, R, leg = f["cam_p"], f["cam_R"], f["leg"]
        if det is not None:
            uv = _project(det["centre"], p0, R, K)
            if uv is not None:
                x, y = px(uv)
                dr.line([x - 9, y - 9, x + 9, y + 9], fill=(255, 40, 40), width=3)
                dr.line([x - 9, y + 9, x + 9, y - 9], fill=(255, 40, 40), width=3)
        if f["est_c"] is not None:
            uv = _project(f["est_c"], p0, R, K)
            if uv is not None:
                x, y = px(uv)
                dr.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 0, 255), width=3)
        # the truth: centre and the opening rectangle
        n = leg.normal / np.linalg.norm(leg.normal)
        upv = leg.up / np.linalg.norm(leg.up)
        side = np.cross(upv, n)
        corners = [leg.centre + a * 0.5 * leg.width_m * side + b * 0.5 * leg.height_m * upv
                   for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        pc = [_project(c, p0, R, K) for c in corners]
        if all(c is not None for c in pc):
            dr.polygon([px(c) for c in pc], outline=(120, 255, 0))
        uv = _project(leg.centre, p0, R, K)
        if uv is not None:
            x, y = px(uv)
            dr.line([x - 11, y, x + 11, y], fill=(120, 255, 0), width=3)
            dr.line([x, y - 11, x, y + 11], fill=(120, 255, 0), width=3)

        # text
        y0 = H * S + 4
        rng = float(np.linalg.norm(leg.centre - f["drone_p"]))
        dr.text((6, y0), "step %d  t %.2f s  leg %d %s (%s)  true range %.2f m  gates a/s/u %s"
                % (f["step"], f["t"], f["leg_i"], leg.name, leg.kind, rng,
                   "/".join("%.2f" % g for g in f["gates"] if g is not None)), fill=(255, 255, 255))
        if det is None:
            reason = "no detection" if last is None else "detection dropped"
            dr.text((6, y0 + 16), "find(): %s" % reason, fill=(255, 120, 120))
        else:
            es, eu, en = _board_err(det["centre"], leg)
            cs, cu_, cn = _board_err(det["centroid"], leg)
            dr.text((6, y0 + 16), "det: r %.2f m  range %.2f m  holes %d  trust u/v %s/%s  clip t/b/l/r %s  -> %s"
                    % (det["radius_m"], det["range_m"], det["n_holes"], *det["trust"],
                       "/".join("%.2f" % c for c in det["clip"]),
                       {True: "ACCEPTED", False: "REJECTED", None: "locate() not run"}[f["accepted"]]),
                    fill=(140, 255, 140) if f["accepted"] else (255, 120, 120))
            dr.text((6, y0 + 32), "centre err   side %+6.1f  up %+6.1f  normal %+6.1f cm   "
                    "centroid err side %+6.1f  up %+6.1f cm" % (100 * es, 100 * eu, 100 * en, 100 * cs, 100 * cu_),
                    fill=(255, 255, 255))
        if f["est_c"] is not None:
            es, eu, en = _board_err(f["est_c"], leg)
            dr.text((6, y0 + 48), "estimate (hits %d) err side %+6.1f  up %+6.1f  normal %+6.1f cm"
                    % (f["est_hits"], 100 * es, 100 * eu, 100 * en), fill=(255, 120, 255))
        dr.text((6, y0 + 68), "lime +/box: TRUE opening   red X: det centre   yellow: inscribed circle   "
                "orange: hole centroid   magenta: fused estimate", fill=(170, 170, 170))
        return np.asarray(canvas)

    # ------------------------------------------------------------------ output
    def rows(self):
        out = []
        for f in self.frames:
            r = dict(step=f["step"], t=round(float(f["t"]), 3), leg=f["leg"].name, kind=f["leg"].kind,
                     true_range_m=round(float(np.linalg.norm(f["leg"].centre - f["drone_p"])), 3),
                     detected=f["det"] is not None, accepted=f["accepted"])
            if f["det"] is not None:
                d = f["det"]
                r.update(radius_m=round(d["radius_m"], 3), u_ok=d["trust"][0], v_ok=d["trust"][1],
                         clip="/".join("%.2f" % c for c in d["clip"]))
                for name, x in (("centre", d["centre"]), ("centroid", d["centroid"])):
                    es, eu, en = _board_err(x, f["leg"])
                    r.update({"%s_side_cm" % name: round(100 * es, 1), "%s_up_cm" % name: round(100 * eu, 1),
                              "%s_normal_cm" % name: round(100 * en, 1)})
            if f["est_c"] is not None:
                es, eu, en = _board_err(f["est_c"], f["leg"])
                r.update(est_side_cm=round(100 * es, 1), est_up_cm=round(100 * eu, 1),
                         est_normal_cm=round(100 * en, 1), est_hits=f["est_hits"])
            out.append(r)
        return out

    def save(self, out_dir, fps=5):
        os.makedirs(out_dir, exist_ok=True)
        import imageio.v2 as imageio
        imgs = []
        for i, f in enumerate(self.frames):
            im = self.render(f)
            imgs.append(im)
            Image.fromarray(im).save(os.path.join(out_dir, "frame_%04d.png" % i))
        rows = self.rows()
        if rows:
            keys = []
            for r in rows:
                keys += [k for k in r if k not in keys]
            with open(os.path.join(out_dir, "errors.csv"), "w", newline="") as fh:
                wr = csv.DictWriter(fh, keys)
                wr.writeheader()
                wr.writerows(rows)
        if imgs:
            imageio.mimsave(os.path.join(out_dir, "perception.gif"), imgs, duration=1000.0 / fps, loop=0)
            try:
                imageio.mimsave(os.path.join(out_dir, "perception.mp4"), imgs, fps=fps, macro_block_size=1)
            except Exception as ex:                     # no imageio-ffmpeg
                print("perception video: no .mp4 (%s); wrote the .gif" % type(ex).__name__)
        print("perception: %d frames -> %s" % (len(imgs), out_dir))
        return rows
