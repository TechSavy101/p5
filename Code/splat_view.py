"""The drone's own camera, as perception saw it on the splat, for the eval video.

    view = SplatView(env, w)          # before env.reset(): watches world w's images and detections
    ... env.step(...) ...
    img = view.frame(height)          # this step's image with the overlays, (height, W, 3) uint8

The images are the ones env.splat rendered for perception, kept rather than rendered
again (except on a step perception did not look, e.g. the finish leg). Drawn over them:
    green tint, circle   this step's detection, accepted by locate()
    red tint, circle     this step's detection, rejected
    yellow ring, cross   the racer's estimate of the opening it flies to (yellow in the
                         chase view too): where the policy thinks it is
    lime rectangle       the TRUE opening
The text gives the leg, the racer's mode and how far the estimate is from the truth:
sideways and up on the board, and through it.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

import perception
from perception_debug import _board_err, _project

GREEN, RED, YELLOW, LIME = (40, 230, 70), (255, 60, 60), (255, 230, 0), (120, 255, 0)
TEXT_H = 34                     # px of text strip at the bottom


class SplatView:
    def __init__(self, env, w=0):
        self.env, self.w = env, w
        self.racer = env.racers[w]
        self._image = None              # (rgb, position, yaw) of this step's render
        self._det = None                # (mask, circle points, accepted) of this step's detection
        self._render = env.splat.render
        self._locate = self.racer.locate
        env.splat.render = self._wrapped_render
        self.racer.locate = self._wrapped_locate

    # ------------------------------------------------------------------ hooks
    def _wrapped_render(self, w, position_m, yaw):
        rgb, depth = self._render(w, position_m, yaw)
        if w == self.w:
            self._image = (rgb.copy(), np.array(position_m, float), float(yaw))
        return rgb, depth

    def _wrapped_locate(self, det, depth_m, state):
        mask, pts = det.get("mask"), det.get("corners")     # locate() clears a rejected one's
        out = self._locate(det, depth_m, state)
        self._det = (mask, pts, out is not None)
        return out

    def begin_step(self):
        """Forget the last step's image and detection: call before env.step()."""
        self._image = self._det = None

    # ------------------------------------------------------------------ drawing
    def frame(self, height):
        """This step's view, `height` px high with its text strip, as a uint8 RGB array."""
        if self._image is None:                             # perception did not look this step
            p, _, yaw = self.env._states()
            self._wrapped_render(self.w, p[self.w], yaw[self.w])
        rgb, p, yaw = self._image
        H, W = rgb.shape[:2]
        rgb = np.clip(rgb, 0.0, 1.0)
        mask, pts, accepted = self._det or (None, None, False)
        colour = GREEN if accepted else RED
        if mask is not None:
            m = np.asarray(mask, bool)
            rgb[m] = 0.65 * rgb[m] + 0.35 * np.array(colour) / 255.0
        h = height - TEXT_H
        S = h / H
        width = int(round(W * S / 2.0)) * 2                 # even: mp4 needs it
        canvas = Image.new("RGB", (width, height))
        canvas.paste(Image.fromarray((rgb * 255).astype(np.uint8)).resize((width, h), Image.BICUBIC))
        dr = ImageDraw.Draw(canvas)
        K, R = perception.camera_matrix(W, H), perception.cam_to_world_rot(yaw)

        def px(x):                                          # world point -> canvas px, or None
            uv = _project(x, p, R, K)
            return None if uv is None else (uv[0] * S, uv[1] * S)

        if pts is not None and len(pts):
            pts = np.asarray(pts, float)
            r = np.linalg.norm(pts - pts.mean(0), axis=1)
            q = [tuple(uv * S) for uv in pts[r > 0.5 * r.max()]]    # not the centre, listed with the circle
            dr.line(q + q[:1], fill=colour, width=2)
        i = self.racer.leg
        legs = self.env.true_legs[self.w]
        text, err = "no window left to fly", ""
        if i < len(legs):
            leg, e = legs[i], self.racer.est.get(i)
            text = "%s  (%s)  %s" % (leg.name, self.racer.mode,
                                     "no detection" if self._det is None else
                                     "detection accepted" if accepted else "detection rejected")
            if leg.kind != "finish":
                n, up = leg.normal / np.linalg.norm(leg.normal), leg.up / np.linalg.norm(leg.up)
                side = np.cross(up, n)
                box = [px(leg.centre + a * leg.width_m / 2 * side + b * leg.height_m / 2 * up)
                       for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
                if all(c is not None for c in box):
                    dr.line(box + box[:1], fill=LIME, width=2)
            if e is not None and leg.kind != "finish":
                c = px(e.c)
                if c is not None:
                    x, y = c
                    dr.ellipse([x - 9, y - 9, x + 9, y + 9], outline=YELLOW, width=3)
                    dr.line([x - 4, y, x + 4, y], fill=YELLOW)
                    dr.line([x, y - 4, x, y + 4], fill=YELLOW)
                err = ("estimate is off by: side %+.0f  up %+.0f  through %+.0f cm"
                       % tuple(100 * k for k in _board_err(e.c, leg)))
        dr.rectangle([0, h, width, height], fill=(0, 0, 0))     # over any line past the image
        dr.text((6, h + 4), "drone camera (splat)   next: " + text, fill=(255, 255, 255))
        dr.text((6, h + 18), err, fill=YELLOW)
        dr.text((width - 112, h + 18), "lime: true opening", fill=LIME)
        return np.asarray(canvas)
