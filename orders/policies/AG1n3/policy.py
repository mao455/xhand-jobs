"""Order-driven picking for Cedar A. All inputs arrive via Policy.step."""

import numpy as np
from robot import Robot, rz
from vision import perceive
from grip import hand, close, PALM_R, OFFSET, DRAG, D_OFFSET
from plan import choices, suggest_slide, Obstacles, corner_stroke


class Obstructed(Exception):
    """Unexpected hand joint displacement before grasping or during a push."""


# Maximum finger deflection with stationary finger commands, in radians.
# Tangential strokes deliberately load the extended middle finger.
GUARD = {
    "approach": 0.011,
    "insert": 0.015,
    "touch": 0.013,
    "ridge": 0.013,
    "press": 0.065,
    "tip": 0.065,
    "slide": 0.068,
    "nudge": 0.068,
}


class Policy:
    streams = ("rgb", "depth")

    def __init__(self):
        self.r = Robot()
        self.flow = self.run()
        self.count = {"red": 0, "blue": 0}
        self.failed = []
        self.slides = []
        self.nudge = 0
        self.debug = False

    def step(self, o):
        self.obs = o
        q, phase = next(self.flow)
        return q.copy(), phase

    def log(self, *args):
        if self.debug:
            print(round(self.obs["t"], 2), *args, flush=True)

    def wait(self, n, name):
        for _ in range(n):
            yield self.cmd, name

    def move(self, path, n, name):
        # Per callback progress, so delayed commands cannot skip ahead.
        # Bound the peak (pi/2 times average for a half-cosine).
        P = np.array([self.cmd, *path])
        delta = abs(np.diff(P, axis=0))
        n = max(
            n,
            int(
                np.ceil(
                    1.65
                    * len(path)
                    * max(delta[:, :7].max() / 0.046, delta[:, 7:].max() / 0.078)
                )
            ),
        )
        for a in (1 - np.cos(np.arange(1, n + 1) * np.pi / n)) * (len(path) / 2):
            i = min(int(a), len(path) - 1)
            self.cmd = P[i] + (P[i + 1] - P[i]) * (a - i)
            yield self.cmd, name
            if name in GUARD:
                err = np.abs(self.cmd[7:] - self.obs["q"][7:])
                if err.max() > GUARD[name]:
                    self.log("blocked", name, float(err.max()))
                    raise Obstructed

    def protect(self, action):
        """On unexpected contact, release the pressure and retreat vertically."""
        try:
            yield from action
        except Obstructed:
            p, R = self.r.fk(self.cmd)
            self.pos = (p + R @ PALM_R.T @ self.offset) * 1000.0
            yield from self.vertical(min(135.0, self.pos[2] + 15), 12, "backoff")
            yield from self.vertical(135.0, 34, "retry")
            return False
        return True

    def waypoint(self, xyz, seed):
        p = 0.001 * np.array(xyz) - self.A @ self.offset
        return self.r.ik(p, self.A @ PALM_R, seed)

    def setup(self, xy, yaw, h, offset=OFFSET):
        self.A = rz(yaw)
        self.offset = offset
        self.pos = np.r_[xy, 135.0]
        base = self.r.home()
        base[6] -= yaw
        self.high = np.r_[self.waypoint(self.pos, base), h]
        yield from self.move([self.high], 40, "position")
        yield from self.wait(6, "above")

    def line(self, target, n, name):
        target = np.array(target, dtype=float)
        length = np.linalg.norm(target - self.pos)
        way = []
        q = self.cmd[:7]
        for p in np.linspace(self.pos, target, max(3, int(np.ceil(length / 10)) + 1))[
            1:
        ]:
            q = self.waypoint(p, q)
            way.append(np.r_[q, self.cmd[7:]])
        self.pos = target
        yield from self.move(way, n, name)

    def vertical(self, z, n, name):
        yield from self.line(np.r_[self.pos[:2], z], n, name)

    def fingers(self, h, n, name):
        yield from self.move([np.r_[self.cmd[:7], h]], n, name)

    def load(self):
        """Use mrad of joint error after settling as a proxy for contact load."""
        return 1000 * (self.cmd[7:] - self.obs["q"][7:])[[1, 2, 6, 7, 8, 9]]

    def pick(self, b, yaw, w, z, inside=None):
        pre = hand(w + 8)
        hold = close(w)
        yield from self.setup(b.xy, yaw, pre)
        yield from self.vertical(z + 29, 31, "approach")
        yield from self.vertical(z, 25, "insert")
        yield from self.wait(8, "settle")
        yield from self.fingers(hold, 15, "pinch")
        yield from self.wait(6, "grip")
        self.log("pinch", self.load().round(1))
        yield from self.vertical(120.0, 38, "lift")
        yield from self.wait(6, "weigh")
        e = self.load()
        self.log("lift", e.round(1))
        if e[0] < 4.0 or max(e[2], e[4]) < 2.0:
            self.failed.append((b.xy, yaw))
            yield from self.fingers(pre, 10, "retry")
            return
        # Four distinct quadrant targets keep successive free drops separated.
        name = b.color
        i = self.count[name]
        dst = self.bins[name][:2] + np.array(
            [36 if i % 2 else -36, 31 if i % 4 < 2 else -31]
        )
        if inside is not None:
            dst = inside
            name = "source"
        yield from self.line(np.r_[dst, 120.0], 62, "carry_" + name)
        yield from self.vertical(65 if inside is None else 74, 26, "lower")
        yield from self.wait(9, "center")
        e = self.load()
        self.log("deliver", name, e.round(1))
        if e[0] > 3.0 and inside is None:
            self.count[name] += 1
            self.failed = []
        yield from self.fingers(hand(w + 13), 13, "release")
        yield from self.wait(6, "free")
        yield from self.vertical(135, 26, "withdraw")

    def slide(self, b, v, start=None, yaw=-0.83):
        self.slides.append((b.xy, v))
        if start is None:
            start = b.xy - v * 7.0
        yield from self.setup(start, yaw, DRAG, D_OFFSET)
        yield from self.vertical(b.top + 9.0, 40, "touch")
        yield from self.vertical(b.top - 1.0, 17, "press")
        yield from self.wait(4, "press")
        yield from self.line(np.r_[start + v * 37, b.top - 1.0], 53, "slide")
        yield from self.vertical(b.top + 12, 17, "unload")
        yield from self.vertical(135, 31, "clear")

    def dislodge(self, ridge, z, v):
        self.nudge += 1
        yield from self.setup(ridge, -0.83, DRAG, D_OFFSET)
        yield from self.vertical(z + 9.0, 40, "ridge")
        yield from self.vertical(z - 2, 19, "tip")
        yield from self.line(np.r_[ridge + v * 30, z - 3.5], 46, "nudge")
        yield from self.vertical(z + 12, 17, "unload")
        yield from self.vertical(135, 31, "clear")

    def run(self):
        self.cmd = np.array(self.obs["cmd"])
        self.bins = {
            k: np.array(b) * 1000.0 for k, b in self.obs["order"]["bins"].items()
        }
        source = self.bins["source"]
        colors = ("red", "blue")
        first = dict(zip(colors, self.obs["order"]["first"]))
        while True:
            # Allow the newly exposed source to reach the RGB-D input.
            yield from self.wait(12, "look")
            second = self.obs["events"]["first"]
            goal = dict.fromkeys(colors, 4) if second else first
            needed = [c for c in colors if self.count[c] < goal[c]]
            if not needed:
                if second:
                    while True:
                        yield self.cmd, "done"
                yield from self.wait(24, "confirm")
                continue
            boxes, clouds = perceive(self.obs)
            obs = Obstacles(clouds, boxes, source)
            self.log("scan", needed, self.count, boxes)
            options = []
            stacked = []
            for b, a, w, z, wall, other in choices(boxes, source, obs):
                if wall < 1.2 or other < 0.8:
                    continue
                if any(
                    abs(a - y) < 0.4 and np.linalg.norm(b.xy - p) < 9
                    for p, y in self.failed[-6:]
                ):
                    continue
                score = (
                    min(wall, other, 11)
                    + b.top * 0.14
                    - abs(a) * 0.56
                    + b.quality * 5
                    - (w - b.w) * 0.2
                )
                if b.color in needed:
                    options.append((score, (b, a, w, z)))
                elif b.bottom > 20:
                    stacked.append((score, (b, a, w, z)))
            if options:
                choice = max(options, key=lambda p: p[0])[1]
                self.log("pick", choice)
                if not (yield from self.protect(self.pick(*choice))):
                    self.failed.append((choice[0].xy, choice[1]))
                continue
            if stacked:
                spot = obs.vacant(source)
                if spot is not None:
                    choice = max(stacked, key=lambda p: p[0])[1]
                    self.log("repack", choice, spot)
                    if not (yield from self.protect(self.pick(*choice, inside=spot))):
                        self.failed.append((choice[0].xy, choice[1]))
                    continue
            slide = suggest_slide(boxes, source, needed, self.slides, obs)
            tilt = obs.tilt(boxes, source, self.nudge)
            if tilt is not None and (
                not slide or (tilt[1] > 41 and (self.nudge + len(self.slides)) % 3 != 2)
            ):
                self.log("tilt", tilt)
                yield from self.protect(self.dislodge(*tilt))
            elif slide:
                b = slide[0]
                # If the usual 7 mm lead-in forces travel parallel to a wall,
                # clip the starting point and use the narrower finger profile.
                margin = source[2:4] * 0.5 - abs(b.xy - source[:2])
                if margin.min() < 19.8:
                    corner = corner_stroke([b], source, needed, self.slides, obs)
                    if corner is not None:
                        self.log("edge", corner)
                        yield from self.protect(self.slide(*corner))
                        continue
                self.log("slide", slide)
                yield from self.protect(self.slide(*slide))
            else:
                corner = corner_stroke(boxes, source, needed, self.slides, obs)
                if corner is not None:
                    self.log("corner", corner)
                    yield from self.protect(self.slide(*corner))
                    continue
                self.log("rescan")
                yield from self.move([self.r.home()], 55, "rescan")
