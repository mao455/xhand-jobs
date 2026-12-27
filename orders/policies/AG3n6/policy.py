"""Autonomous two-stage block sorting controller for the simulated XHand."""

from collections import Counter, deque

import numpy as np

from motion import Arm, Unreachable, plan_drag, plan_pick
from select_grasp import Clearance, observe

COLORS = ("red", "blue")


class Policy:
    streams = ("geometry", "rgb", "mask")

    def __init__(self):
        self.arm = Arm()
        self.test = Clearance()
        self.queue = deque()
        self.after = None
        self.colors = {}
        self.votes = {}
        self.tries = Counter()
        self.last = "start"

    def identify(self, bs, o):
        if len(self.colors) == 8:
            return
        mask, rgb = o["mask"], o["rgb"]
        if rgb is None:
            return
        for b in bs:
            pixels = rgb[mask == b.key]
            if len(pixels):
                d = pixels[:, 0].astype(int) - pixels[:, 2]
                red, blue = (d > 60).sum(), (d < -60).sum()
                score = int(red - blue)
                if abs(score) > abs(self.votes.get(b.key, 0)):
                    self.votes[b.key] = score
                    if abs(score) >= 4:
                        self.colors[b.key] = "red" if score > 0 else "blue"
        for name in COLORS:
            if list(self.colors.values()).count(name) == 4:
                for b in bs:
                    self.colors.setdefault(b.key, "blue" if name == "red" else "red")

    def destination(self, bin_name, bs):
        center = np.asarray(self.bins[bin_name][:2])
        points = center + np.array(
            [[x, y] for x in (0.039, -0.039) for y in (-0.033, 0.033)]
        )
        occ = [v.p[:2] for v in bs if v.inside(self.bins[bin_name])]
        if not occ:
            return points[0]
        return max(points, key=lambda p: min(np.linalg.norm(p - y) for y in occ))

    def plan(self, bs, o):
        cmd = o["cmd"]
        first = o["events"].get("first", False)
        need = dict(zip(COLORS, [4, 4] if first else o["order"]["first"]))
        left = []
        for b in bs:
            b.color = self.colors.get(b.key)
            if b.color and b.inside(self.bins[b.color]):
                need[b.color] -= 1
            else:
                left.append(b)
        if not left and first:
            self.queue.extend([(cmd, "done")] * 60)
            return
        if (
            not any(need.values())
            and not first
            and all(v.inside(self.bins["source"]) for v in left)
        ):
            self.queue.extend([(cmd, "await-first")] * 7)
            return
        choices = self.test.choices(left, self.bins)
        eligible = [b for b in left if need.get(b.color, 0) > 0]

        def priority(c):
            return (
                min(c.gap * 1e3, 5)
                + c.b.p[2] * 105
                - abs(c.yaw + 0.72) * 0.65
                - self.tries[c.b.key] * 4
            )

        for v in sorted(choices, key=priority, reverse=True):
            if v.gap < 0.0006 or v.b not in eligible:
                continue
            b = v.b
            dest = self.destination(b.color, bs)
            try:
                take, carry = plan_pick(self.arm, cmd, v, dest)
            except Unreachable:
                continue
            self.queue.extend(take)
            self.after = (v, carry)
            self.last = (
                "pick",
                b.key,
                b.color,
                round(v.yaw, 2),
                round(v.gap * 1000, 1),
            )
            return
        if self.rearrange(left, eligible, cmd):
            return
        self.queue.extend([(cmd, "observe")] * 12)
        self.last = "blocked"

    def rearrange(self, left, eligible, cmd):
        center = np.asarray(self.bins["source"][:2])
        # Separate leaning stacks by sweeping across the high part with one fingertip.
        tilted = [b for b in left if not b.flat]
        for b in sorted(tilted, key=lambda v: -v.top):
            if self.tries[b.key] >= 4:
                continue
            top = b.p + b.R @ (b.half * np.clip(b.R[2] * 20, -1, 1))
            others = [v for v in left if v != b]
            sweep = []
            for ang in np.arange(16) * np.pi / 8:
                vec = np.array([np.cos(ang), np.sin(ang)])
                start = top[:2] - vec * 0.034
                end = top[:2] + vec * 0.036
                margin = np.array([0.127, 0.103]) - np.maximum(
                    abs(start - center), abs(end - center)
                )
                z = b.top - 0.012
                if z < 0.052 and margin.min() < 0.019:
                    continue
                if any(
                    v.top > z - 0.002 and np.linalg.norm(v.p[:2] - start) < 0.041
                    for v in others
                ):
                    continue
                goal = b.p[:2] + vec * 0.035
                free = min([np.linalg.norm(v.p[:2] - goal) for v in others] + [0.09])
                gap = min(np.array([0.127, 0.103]) - abs(goal - center))
                if gap < 0.026:
                    continue
                sweep.append(
                    (
                        min(0.065, gap) + free,
                        np.r_[start, z],
                        np.r_[end - start, 0],
                        ang,
                    )
                )
            for _, start, vec, angle in sorted(sweep, key=lambda v: -v[0]):
                if self.drag(cmd, b, start, vec, angle, 0.0):
                    return True
            # A tilted block supported by a wall has no room behind it.
            # Pull its highest ridge inward and let it roll onto a flat face.
            edge = np.array([0.127, 0.103]) - abs(top[:2] - center)
            if edge.min() > 0.013:
                k = edge.argmin()
                pull = np.zeros(2)
                pull[k] = np.sign(center[k] - top[k])
                angle = np.arctan2(pull[1], pull[0])
                start = top.copy()
                start[:2] -= pull * 0.001
                if self.drag(
                    cmd,
                    b,
                    start,
                    np.r_[pull * 0.037, 0],
                    angle,
                    0.0020 + 0.0005 * self.tries[b.key],
                ):
                    return True
        plans = []
        for b in left:
            if not b.flat or not b.inside(self.bins["source"]):
                continue
            others = [v for v in left if v != b]
            if any(
                v.top > b.top + 0.008 and np.linalg.norm(v.p[:2] - b.p[:2]) < 0.043
                for v in others
            ):
                continue
            for angle in np.arange(16) * np.pi / 8:
                vec = np.array([np.cos(angle), np.sin(angle)])
                origin = b.p[:2] - vec * 0.004
                goal = b.p[:2] + vec * 0.040
                gap = min(np.array([0.127, 0.103]) - np.abs(goal - center))
                other = min([np.linalg.norm(v.p[:2] - goal) for v in others] + [0.09])
                if gap < 0.031 or other < 0.045:
                    continue
                score = (
                    min(0.06, gap)
                    + 0.7 * min(0.078, other)
                    + 0.03 * (b in eligible)
                    - 0.022 * self.tries[b.key]
                )
                plans.append(
                    (score, b, np.r_[origin, b.top], np.r_[vec * 0.042, 0], angle)
                )
        for _, b, start, vec, ang in sorted(plans, key=lambda p: -p[0]):
            if self.drag(cmd, b, start, vec, ang, 0.00135):
                return True
        return False

    def drag(self, cmd, b, start, vec, ang, depth):
        yaws = [(ang + i * np.pi + np.pi) % (2 * np.pi) - np.pi for i in range(2)]
        # Limit peak pressure on narrow, upright stock near the base.
        # Select the wrist orientation with less coupling to vertical force.
        if (
            b.height > 0.034
            and vec[0] > 0.024
            and start[0] < self.bins["source"][0]
            and b.flat
        ):
            yaws.sort(key=np.cos)
        else:
            yaws.sort(key=lambda x: abs(x + 0.65))
        for yaw in yaws:
            try:
                frames = plan_drag(self.arm, cmd, start, vec, yaw, depth)
            except Unreachable:
                continue
            self.tries[b.key] += 1
            self.queue.extend(frames)
            self.last = (
                "drag" if depth else "sweep",
                b.key,
                b.color,
                round(yaw, 2),
                vec.round(3),
            )
            return True
        return False

    def step(self, o):
        if self.queue:
            return self.queue.popleft()
        if not o.get("geometry"):
            return o["cmd"], "observe"
        self.bins = o["order"]["bins"]
        bs = observe(o["geometry"])
        if len(bs) != 8:
            return o["cmd"], "observe"
        self.identify(bs, o)
        if self.after is not None:
            c, carry = self.after
            b = next(b for b in bs if b.key == c.b.key)
            self.after = None
            if b.p[2] > 0.101 and np.linalg.norm(b.p[:2] - c.tip[:2]) < 0.022:
                self.queue.extend(carry)
            else:
                self.tries[b.key] += 1
                q = np.r_[o["cmd"][:7], c.g.neutral + c.g.opening * 2.5]
                self.queue.extend([(q, "retry")] * 30)
        else:
            self.plan(bs, o)
        return self.queue.popleft()
