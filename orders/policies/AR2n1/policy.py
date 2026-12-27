"""Cedar A. Observe -> choose -> approach -> pinch -> check lift -> transfer -> release.
An empty lift or contact on descent returns to observation. Only the first
business event enables the second part of the job.
"""

from collections import Counter
import numpy as np
from robot import Robot
from grip import Grip, ease
from vision import see
from selectgrip import Planner, covered, slide_vector, vacant

COLORS = ("red", "blue")
VIEW = np.array([0.428, -0.119, 0.165])


class Policy:
    streams = ("ideal", "mask", "rgb")

    def __init__(self):
        self.robot = Robot()
        self.planner = Planner()
        self.script = None
        self.fail = Counter()
        self.slides = Counter()
        self.placed = {}
        self.confirmed = set()
        self.turn = 0

    def step(self, o):
        self.o = o
        if self.script is None:
            self.q = np.array(o["cmd"], float)
            self.script = self.run()
        return next(self.script)

    def tick(self, phase):
        return self.q.copy(), phase

    def wait(self, n, phase):
        for _ in range(n):
            yield self.tick(phase)

    def fingers(self, hand, n, phase):
        old = self.q[7:].copy()
        for t in ease(n):
            self.q[7:] = old + t * (hand - old)
            yield self.tick(phase)

    def move(self, pos, yaw, n, phase, hand=None, monitor=False):
        # Use the last command as the IK seed. Retime by number of decisions,
        # so a slow frame never advances the trajectory by several samples.
        start = self.pos
        turn = yaw - self.yaw
        old = self.q[7:].copy()
        for t in ease(n):
            self.pos = start + t * (pos - start)
            a = self.yaw + turn * t
            g = self.grip if turn == 0 else Grip(self.width, a)
            arm = g.ik(self.robot, self.pos, self.q)
            while np.max(abs(arm - self.q[:7])) > 0.049:
                self.q[:7] += (arm - self.q[:7]) * (
                    0.048 / np.max(abs(arm - self.q[:7]))
                )
                yield self.tick(phase)
            self.q[:7] = arm
            if hand is not None:
                self.q[7:] = old + t * (hand - old)
            yield self.tick(phase)
            if monitor and np.max(np.abs(self.o["q"][7:] - self.q[7:])) > 0.011:
                return False
        self.yaw = yaw
        return True

    def view(self):
        n = int(max(58, abs(self.yaw) * 46))
        yield from self.move(VIEW, 0.0, n, "survey")
        yield from self.wait(10, "wait image")

    def choose(self, parts, goal):
        options = self.planner.options(self.bins["source"], parts, self.fail)
        clear = [u for u in options if not covered(u.part, parts)]
        wanted = [u for u in clear if goal[u.part.color] > 0]
        for p in wanted:
            if (
                p.clearance >= 0.0018
                and self.fail[p.part.key] < 2
                and p.part.peak is None
            ):
                return "pick", p
        if not clear:
            return None, None
        # If the requested colour is buried, move a top piece aside first.
        if len(parts) > 1:
            for p in clear:
                if (
                    (p.part.p[2] > 0.039 or sum(self.slides.values()) >= 2)
                    and p.clearance >= 0.0018
                    and self.fail[p.part.key] < 2
                    and p.part.peak is None
                ):
                    return "stage", p
        candidates = wanted or clear
        if candidates:
            p = max(candidates, key=lambda u: u.score - 10 * self.slides[u.part.key])
            return "slide", p
        return None, None

    def slide(self, item, parts):
        src = self.bins["source"]
        self.slides[item.key] += 1
        self.fail[item.key] = 0
        self.turn += 1
        v = slide_vector(item, src, parts, self.slides[item.key])
        print("slide", item.key, item.p.round(4), v.round(4), flush=True)
        # Press a little behind the centre, to counter the tipping moment
        # from friction on the bottom of the block.
        rear = 0.009 if item.size[2] > 0.035 else 0.007
        xy = item.p[:2] - rear * v / np.linalg.norm(v)
        if item.peak is not None:
            # A high corner, not the centre of the footprint, is reachable.
            span = np.array(src[2:4]) / 2 - 0.016
            xy = src[:2] + np.clip(item.peak - src[:2], -span, span)
            v *= 0.72
        tip = np.r_[xy, item.top - 0.00235]
        self.width = 0.030
        self.grip = g = Grip(self.width, 0.0)
        g.off = np.array([-0.004, 0.115, -0.14006])
        hand = np.array(
            [1.30, 0.90, 1.45, 0, 0.015, 0.015, 0.75, 0.605, 0.015, 0.015, 0.015, 0.015]
        )
        self.pos = self.robot.fk(self.q)[0] + g.off
        above = tip.copy()
        above[2] = 0.119
        yield from self.move(above, 0.0, 52, "prepare slide", hand)
        yield from self.move(tip + [0, 0, 0.012], 0.0, 33, "hover")
        yield from self.move(tip, 0.0, 24, "press")
        if item.peak is None:
            yield from self.move(tip + np.r_[v, 0], 0.0, 44, "slide")
        else:
            # Follow a receding surface at low speed. Stop descending
            # when the observed middle joints deflect under the load.
            for u in ease(50):
                err = np.max(abs(self.q[13:15] - self.o["q"][13:15]))
                dz = -0.00028 if err < 0.003 else (0.00030 if err > 0.024 else 0.0)
                z = max(item.top - 0.014, self.pos[2] + dz)
                yield from self.move(np.r_[xy + u * v, z], 0.0, 1, "level")
        yield from self.move(above + np.r_[v, 0], 0.0, 38, "back up")

    def destination(self, col):
        x, y = self.bins[col][:2]
        k = sum(c == col for c in self.placed.values()) % 4
        return np.array(
            [
                x + (-0.034 if k % 2 == 0 else 0.034),
                y + (0.031 if k < 2 else -0.031),
                0.060,
            ]
        )

    def execute(self, u, staging):
        obj = u.part
        self.turn += 1
        self.width = u.grip.width
        self.grip = g = u.grip
        a = u.angle
        self.pos = self.robot.fk(self.q)[0] + Grip(self.width, self.yaw).off
        above = np.array([*u.pos[:2], 0.122])
        target = self.destination(obj.color) if staging is None else staging
        print(
            "pick",
            self.turn,
            round(self.o["t"], 2),
            obj.key,
            obj.color,
            np.round(obj.p * 1000, 1),
            obj.size,
            round(a, 3),
            round(u.clearance * 1000, 2),
            u.shift,
            "to",
            target[:2].round(3),
            flush=True,
        )
        yield from self.move(above, a, int(max(49, abs(a) * 46)), "align", g.pre)
        yield from self.wait(6, "align")
        ok = yield from self.move(u.pos, a, 46, "lower", monitor=True)
        if ok:
            yield from self.wait(8, "settle")
            ok = np.max(abs(self.o["q"][7:] - self.q[7:])) < 0.010
        if ok:
            yield from self.fingers(g.close, 15, "pinch")
            yield from self.wait(8, "pinch")
        else:
            print("obstruction", self.pos, flush=True)
        yield from self.move(above, a, 42, "lift")
        yield from self.wait(5, "check")
        deflection = (self.q - np.array(self.o["q"]))[[8, 13]]
        print("lift", np.round(deflection * 1000, 2), flush=True)
        if not ok or min(deflection) < 0.0045:
            self.fail[obj.key] += 1
            yield from self.fingers(g.pre, 13, "retry")
            return
        # A hidden rider may have come up on top of the target. Check
        # the elevated cluster before crossing either bin rim.
        lifted = [p.key for p in see(self.o) if p.p[2] > 0.090]
        if any(key != obj.key for key in lifted):
            self.fail[obj.key] += 1
            yield from self.move(u.pos + [0, 0, 0.014], a, 40, "return extra")
            yield from self.fingers(g.pre, 15, "retry")
            yield from self.move(above, a, 36, "withdraw")
            return
        high = target.copy()
        high[2] = above[2]
        yield from self.move(high, a, 76, "carry")
        yield from self.move(target, a, 30, "place")
        yield from self.wait(9, "steady")
        held = min((self.q - self.o["q"])[[8, 13]]) > 0.003
        yield from self.fingers(g.pre, 15, "release")
        yield from self.wait(8, "release")
        yield from self.move(high, a, 28, "withdraw")
        if staging is None and held:
            self.placed[obj.key] = obj.color

    def inventory(self, seen):
        # Entries predicted at release survive temporary occlusion. A
        # positive sighting always overrides the prediction.
        src = []
        misplaced = []
        for p in seen:
            x, y, length, width, _, _ = self.bins[p.color]
            in_box = abs(p.p[0] - x) < length / 2 and abs(p.p[1] - y) < width / 2
            if in_box:
                self.placed[p.key] = p.color
                self.confirmed.add(p.key)
            else:
                self.placed.pop(p.key, None)
                self.confirmed.discard(p.key)
                if p.p[1] < 0.012:
                    src.append(p)
                else:
                    misplaced.append(p)
        return src, misplaced

    def correction(self, seen, misplaced):
        # A part which landed in the opposite box can be picked again.
        # Return it to source first, preserving the first order constraint.
        for p in misplaced:
            bin_name = "blue" if p.color == "red" else "red"
            bin_spec = self.bins[bin_name]
            if np.max(abs(p.p[:2] - bin_spec[:2])) > 0.080:
                continue
            group = [b for b in seen if np.max(abs(b.p[:2] - bin_spec[:2])) < 0.095]
            if covered(p, group):
                continue
            for opt in self.planner.options(bin_spec, group, self.fail):
                if opt.part is p and opt.clearance > 0.002 and self.fail[p.key] < 2:
                    return opt
        return None

    def run(self):
        while self.o["stamp"] < 0:
            yield self.tick("init")
        order = self.o["order"]
        self.bins = order["bins"]
        self.yaw = 0.0
        self.width = 0.030
        self.grip = Grip(self.width, self.yaw)
        self.pos = self.robot.fk(self.q)[0] + self.grip.off
        begin = self.q.copy()
        final = np.r_[self.grip.ik(self.robot, VIEW, self.q), self.grip.pre]
        for t in ease(56):
            self.q = begin + t * (final - begin)
            yield self.tick("start")
        self.pos = VIEW
        yield from self.wait(10, "wait image")
        missing = 0
        while True:
            seen = see(self.o)
            parts, misplaced = self.inventory(seen)
            stage = self.o["events"]["first"]
            count = Counter(self.placed.values())
            goal = {
                col: (4 if stage else order["first"][j]) - count[col]
                for j, col in enumerate(COLORS)
            }
            print(
                "observe",
                round(self.o["t"], 2),
                len(parts),
                count,
                stage,
                goal,
                flush=True,
            )
            if (
                max(goal.values()) == 0
                and stage
                and not parts
                and not misplaced
                and (len(self.confirmed) == 8 or missing >= 5)
            ):
                print("finish: observed in receivers", len(self.confirmed), flush=True)
                yield from self.wait(35, "final check")
                while True:
                    yield self.tick("done")
            u = self.correction(seen, misplaced)
            if u is not None:
                mode = "stage"
            else:
                mode, u = (
                    self.choose(parts, goal) if max(goal.values()) > 0 else (None, None)
                )
            if u is None:
                missing += 1
                yield from self.wait(30, "await order")
                if missing % 3 == 0:
                    offset = (
                        [0.055, 0.075, 0.012]
                        if missing % 6
                        else [-0.055, -0.032, 0.012]
                    )
                    yield from self.move(VIEW + offset, 0.0, 35, "look")
                    yield from self.wait(12, "look")
                continue
            missing = 0
            if mode == "slide":
                yield from self.slide(u.part, parts)
            else:
                stage_at = (
                    vacant(self.bins["source"], parts, u.part)
                    if mode == "stage"
                    else None
                )
                yield from self.execute(u, stage_at)
            yield from self.view()
