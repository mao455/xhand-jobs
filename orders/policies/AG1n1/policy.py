"""Closed-loop single-arm sorting on the 60 Hz position interface."""

import numpy as np
from grip import Slider, Grip, Robot, smooth
from perception import measure
from planner import candidates, separate, restage

COLORS = ("red", "blue")
SLOTS = np.array([(-34, 30), (34, -30), (34, 30), (-34, -30)])


class Policy:
    streams = ("clouds",)

    def __init__(self):
        self.r = Robot()
        self.home = self.r.home()
        self.q = self.home.copy()
        self.flow = self.work()
        self.count = dict.fromkeys(COLORS, 0)
        self.history = []
        self.strokes = []
        self.pick = None
        self.pending = None

    def step(self, o):
        self.o = o
        self.meas = np.asarray(o["q"])
        return next(self.flow)

    def move(self, q, phase):
        while True:
            delta = q - self.q
            factor = max(
                abs(delta[:7]).max() / 0.043, abs(delta[7:]).max() / 0.072, 1.0
            )
            self.q = self.q + delta / factor
            yield self.q.copy(), phase
            if factor <= 1:
                break

    def joint(self, q, phase, n=10):
        start = self.q
        n = max(
            n,
            int(np.max(abs(q[:7] - start[:7])) * 42),
            int(np.max(abs(q[7:] - start[7:])) * 24),
        )
        for i in range(n):
            yield from self.move(start + smooth((i + 1) / n) * (q - start), phase)

    def wait(self, n, phase):
        for _ in range(n):
            yield self.q.copy(), phase

    def travel(self, xyz, yaw, n, phase, guard=False):
        start = self.xyz.copy()
        a0 = self.yaw
        self.blocked = False
        for i in range(n):
            s = smooth((i + 1) / n)
            self.xyz = start + (xyz - start) * s
            self.yaw = a0 + (yaw - a0) * s
            arm = self.g.arm(self.r, self.q, self.xyz, self.yaw)
            yield from self.move(np.r_[arm, self.q[7:]], phase)
            if guard:
                err = abs(self.meas[7:] - self.q[7:])
                if err.max() > 0.007:
                    self.blocked = True
                    break

    def fingers(self, h, n, phase):
        start = self.q[7:]
        for i in range(n):
            yield from self.move(
                np.r_[self.q[:7], start + (h - start) * ((i + 1) / n)], phase
            )

    def loaded(self):
        # Settled tracking errors on the two sides of the pinch.
        e = self.q - self.meas
        return e[8] > 0.0015 and e[13] + e[15] > 0.0014

    def confirm_drop(self):
        """Reconcile the last placement with the unobstructed view from home."""
        if self.pending is None:
            return
        col, dest, held = self.pending
        self.pending = None
        pts = self.o["clouds"][col].astype(float) * 1000
        at_slot = (np.linalg.norm(pts[:, :2] - dest, axis=1) < 26).sum()
        src = np.asarray(self.order["bins"]["source"]) * 1000
        at_source = (abs(pts[:, :2] - src[:2]) < src[2:4] / 2).all(1).sum()
        if at_slot >= 90 or (held and (at_slot >= 25 or at_source < 100)):
            self.count[col] += 1

    def slide(self, xy, z, v):
        self.g = g = Slider()
        a = np.arctan2(-v[1], -v[0])
        if abs(a) > 1.8:
            a -= np.sign(a) * np.pi
        self.yaw = a
        self.xyz = np.r_[xy, 111.0]
        arm = g.arm(self.r, self.home, self.xyz, a)
        yield from self.joint(np.r_[arm, g.pre], "prepare_slide", 32)
        yield from self.wait(5, "pause")
        yield from self.travel(np.r_[xy, z + 13], a, 33, "point")
        yield from self.wait(5, "pause")
        yield from self.travel(np.r_[xy, z - 2.1], a, 30, "press", True)
        level = self.xyz[2]
        for i in range(50):
            if abs(self.meas[7:] - self.q[7:]).max() > 0.024:
                break
            yield from self.travel(
                np.r_[xy + v * smooth((i + 1) / 50), level], a, 1, "slide"
            )
        yield from self.travel(self.xyz + [0, 0, 10], a, 14, "unload")
        yield from self.travel(np.r_[self.xyz[:2], 120.0], a, 34, "pullup")

    def operation(self, pick, buffer=None):
        self.pick = pick
        col = pick.color
        g = self.g = Grip(pick.w, 3.6, 2.0)
        self.xyz = np.r_[pick.xy, 122.0]
        self.yaw = pick.yaw
        arm = g.arm(self.r, self.home, self.xyz, self.yaw)
        q = np.r_[arm, g.pre]
        yield from self.joint(q, "aim_" + col, 32)
        yield from self.wait(6, "aim")
        yield from self.travel(np.r_[pick.xy, 75.0], pick.yaw, 20, "approach")
        yield from self.wait(4, "align")
        yield from self.travel(
            np.r_[pick.xy, pick.z], pick.yaw, round((75 - pick.z) * 1.25), "lower", True
        )
        if self.blocked:
            yield from self.travel(np.r_[pick.xy, 120.0], pick.yaw, 45, "backoff")
            return False
        yield from self.wait(9, "settle")
        yield from self.fingers(g.squeeze, 16, "pinch")
        yield from self.wait(8, "check")
        yield from self.travel(np.r_[pick.xy, 111.0], pick.yaw, 48, "lift")
        yield from self.wait(8, "sense")
        if not self.loaded():
            yield from self.fingers(g.pre, 10, "empty")
            return False
        if buffer is None:
            dest = np.array(self.order["bins"][col][:2]) * 1000
            j = self.count[col]
            dest += SLOTS[j]
        else:
            dest = buffer
        yaw = pick.yaw * 0.45
        n = max(
            78,
            int(abs(pick.yaw - yaw) * 55),
            int(np.linalg.norm(dest - pick.xy) * 0.27),
        )
        yield from self.travel(
            np.r_[dest, 111.0], yaw, n, "carry_" + col if buffer is None else "restage"
        )
        yield from self.travel(np.r_[dest, 62.0], yaw, 28, "place")
        yield from self.wait(9, "place")
        held = self.loaded()
        yield from self.fingers(g.pre, 10, "release")
        yield from self.wait(7, "release")
        yield from self.travel(np.r_[dest, 133.0], yaw, 30, "clear")
        if buffer is None:
            self.pending = (col, dest, held)
        return held

    def work(self):
        self.order = self.o["order"]
        first = dict(zip(COLORS, self.order["first"]))
        confirmed = False
        while True:
            yield from self.joint(self.home, "observe", 32)
            yield from self.wait(14, "scan")
            self.confirm_drop()
            if not self.o["events"]["first"] and self.count == first:
                yield from self.wait(47, "await_first")
                if not self.o["events"]["first"]:
                    continue
            if not confirmed and self.o["events"]["first"]:
                confirmed = True
                self.count = first.copy()
            goal = dict.fromkeys(COLORS, 4) if confirmed else first
            if goal == self.count and confirmed:
                while True:
                    yield self.q.copy(), "done"
            boxes, points = measure(self.o["clouds"], self.order)
            options = list(candidates(boxes, points, self.order, self.history))
            desired = [c for c in COLORS if self.count[c] < goal[c]]
            pick = max(
                (p for p in options if p.color in desired),
                key=lambda p: p.score,
                default=None,
            )
            buffer = None
            if pick is None or pick.score < -10:
                local = restage(options, points, self.order, desired)
                if local is not None:
                    pick, buffer = local
                else:
                    cmd = separate(
                        boxes,
                        points,
                        self.order,
                        desired,
                        self.strokes,
                        self.o["clouds"],
                    )
                    if cmd is not None:
                        yield from self.slide(*cmd)
                        self.strokes.append((cmd[0], cmd[0] + cmd[2]))
                    else:
                        yield from self.wait(20, "look")
                    continue
            ok = yield from self.operation(pick, buffer)
            if ok:
                self.history = []
                self.strokes = []
            else:
                self.history = (self.history + [(pick.xy, pick.yaw)])[-12:]
