"""Order A. A fresh, observation-driven pick plan after every approach."""

import math

import numpy as np

import plan
from robot import DOWN, Robot, rz
from see import detect

COLORS = ("red", "blue")
SLOTS = [[-37, -31], [37, 31], [-37, 31], [37, -31]]


class Policy:
    streams = ("clouds",)

    def __init__(self):
        self.r = Robot()
        self.grips = plan.load()
        self.actions = self.run()
        self.count = {c: 0 for c in COLORS}
        self.failed = []
        self.recent = []
        self.candidate = None
        self.log = []

    def step(self, o):
        self.o = o
        target, phase = next(self.actions)
        return target.copy(), phase

    def pause(self, n, label):
        for i in range(n):
            yield self.q, label

    def move(self, points, n, label, monitor=False):
        # Parameterize by decisions, so a delayed callback holds the pose
        # without skipping a point. Reserve margin below the rate limits.
        path = np.vstack([self.q, *points])
        length = len(points)
        rate = np.maximum(
            np.max(abs(np.diff(path, axis=0)[:, :7])) / 0.040,
            np.max(abs(np.diff(path, axis=0)[:, 7:])) / 0.063,
        )
        n = max(n, math.ceil(rate * length * 1.51))
        for k in range(1, n + 1):
            u = k / n
            x = u * u * (3 - 2 * u) * length
            i = min(int(x), length - 1)
            if monitor and self.blocked():
                return False
            self.q = path[i] + (x - i) * (path[i + 1] - path[i])
            yield self.q, label
        return True

    def blocked(self):
        # Finger position error while moving the arm with the hand held open.
        diff = self.q[7:] - self.o["q"][7:]
        return max(abs(diff)) > 0.025 or np.linalg.norm(diff) > 0.042

    def vertical(self, xy, z0, z1, angle, R, offset, hand):
        # Convert the desired contact location to a world palm pose.
        W = rz(angle)
        U = W @ R
        origin = np.r_[xy / 1000, 0] - W @ offset
        seed = self.r.home()
        path = []
        for z in np.linspace(z0, z1, 8):
            p = origin + [0, 0, z / 1000]
            seed = self.r.ik(p, U, seed)
            if np.linalg.norm(self.r.fk(seed)[0] - p) > 0.00005:
                return None
            path.append(np.r_[seed, hand])
        return np.array(path)

    def pick(self, act):
        g = act.g
        path = self.vertical(act.p.xy, 149, act.z, act.yaw, g.R, g.offset, g.opened)
        if path is None:
            return False
        yield from self.move([path[0]], 48, "approach")
        yield from self.pause(8, "aim")
        ok = yield from self.move(path[1:], 55, "lower", True)
        for _ in range(9):
            if not ok or self.blocked():
                yield from self.move([path[0]], 48, "obstruction")
                return False
            yield self.q, "align"
        yield from self.move([np.r_[self.q[:7], g.closed]], 15, "close")
        yield from self.pause(9, "seat")
        path[:, 7:] = g.closed
        yield from self.move(path[-2::-1], 43, "lift")
        yield from self.pause(10, "weigh")
        if not self.held():
            yield from self.move([np.r_[self.q[:7], g.opened]], 12, "empty")
            yield from self.move([self.r.home()], 50, "survey")
            yield from self.pause(15, "look")
            return False
        return True

    def held(self):
        # With motion stopped, opposing servos remain deflected against
        # a held block. Test both sides at lift and just before release.
        diff = self.q - self.o["q"]
        return diff[8] > 0.003 and diff[13] + diff[15] > 0.003

    def place(self, act):
        col = act.p.col
        g = act.g
        center = self.bins[col][:2]
        slot = center + SLOTS[self.count[col] % 4]
        path = self.vertical(slot, 145, 67, act.yaw, g.R, g.offset, g.closed)
        if path is None:
            path = self.vertical(slot, 145, 67, 0, g.R, g.offset, g.closed)
        yield from self.move([path[0]], 77, "carry_" + col)
        yield from self.pause(6, "brake")
        yield from self.move(path[1:], 35, "place")
        yield from self.pause(10, "settle")
        if self.held():
            self.count[col] += 1
        yield from self.move([np.r_[self.q[:7], g.opened]], 11, "release")
        yield from self.pause(9, "free")
        path[:, 7:] = g.opened
        yield from self.move(path[-2::-1], 30, "clear")
        yield from self.pause(12, "look")

    def scan(self, need):
        self.parts, self.clean = detect(self.o["clouds"], self.order)
        options = plan.candidates(
            self.parts, self.bins["source"], self.grips, need, self.failed
        )
        if not options or options[0].near < 2:
            options += plan.candidates(
                self.parts, self.bins["source"], self.grips, need, self.failed, True
            )
            options.sort(key=lambda a: -a.merit)
        self.options = options
        if options:
            c = options[0]
            if c.near > -0.7 and c.merit > 2 and c.p.score > 1.32:
                return c
        return None

    def run(self):
        self.q = np.array(self.o["cmd"])
        self.order = self.o["order"]
        self.bins = {k: np.array(v) * 1000 for k, v in self.order["bins"].items()}
        first = dict(zip(COLORS, self.order["first"]))
        while self.o["stamp"] < 0:
            yield self.q, "observe"
        while True:
            # A new quota can only come from the external first-order event.
            need = {
                c: (4 if self.o["events"]["first"] else first[c]) - self.count[c]
                for c in COLORS
            }
            if max(need.values()) <= 0:
                if not self.o["events"]["first"]:
                    yield from self.pause(30, "first")
                    continue
                while True:
                    yield self.q, "done"
            act = self.candidate = self.scan(need)
            if act is None:
                yield from self.rearrange(need)
                continue
            self.log.append(
                (
                    round(self.o["t"], 2),
                    act.p.col,
                    act.p.xy.round(1),
                    round(act.yaw, 2),
                    act.g.mode,
                    round(act.wall, 1),
                    round(act.near, 1),
                )
            )
            yield self.q, "plan"
            if (yield from self.pick(act)):
                yield from self.place(act)
                self.failed = []
            else:
                self.failed = (self.failed + [act])[-4:]
                yield from self.pause(22, "retry")

    def rearrange(self, need):
        # The thumb is the lowest point in this posture. Approach the
        # trailing part of the top face and let compliance supply preload.
        b = self.bins["source"]
        options = plan.slides(self.parts, b, need, self.recent)
        hand = np.array([1.68, 0.02, 0.61, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        tip = np.array([0.0080832, 0.05424518, -0.13592828])
        for _, p, a, u, travel in options[:12]:
            pos = p.xy - u * 9.5
            path = self.vertical(pos, 155, p.top + 7, a, DOWN, tip, hand)
            if path is None:
                continue
            depart = self.vertical(pos + u * travel, p.top + 7, 155, a, DOWN, tip, hand)
            if depart is None:
                continue
            self.recent = (self.recent + [(p.xy, a)])[-5:]
            R = rz(a) @ DOWN
            off = rz(a) @ tip

            def at(x, z):
                target = np.r_[pos + x * u, p.top + z] / 1000 - off
                return np.r_[self.r.ik(target, R, path[-1]), hand]

            yield self.q, "drag_plan"
            yield from self.move([path[0]], 50, "seek")
            yield from self.pause(8, "aim")
            ok = yield from self.move(path[1:], 45, "probe", True)
            if ok:
                yield from self.pause(6, "aim")
                ok = not self.blocked()
            if ok:
                yield from self.move([at(0, -3.2)], 23, "touch")
                for step in range(1, travel + 1):
                    if np.max(abs(self.o["q"][7:] - hand)) > 0.14:
                        break
                    self.q = at(step, -3.2)
                    yield self.q, "slide"
                yield from self.move([at(step, 9)], 21, "untouch")
                yield from self.move(depart[1:], 38, "withdraw")
            else:
                yield from self.move([path[0]], 45, "withdraw")
            yield from self.move([self.r.home()], 50, "survey")
            yield from self.pause(16, "look")
            return
        yield from self.move([self.r.home()], 40, "survey")
        yield from self.pause(25, "rescan")
