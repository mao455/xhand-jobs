"""C2 paired inspection. Only order and the registration event enter the plan."""
from pathlib import Path

import mujoco as mj
import numpy as np

from grip import ORIENTATION, grasp
from robot import PALM, Robot


class Arm(Robot):
    """Use the public Robot.ik and Robot.home with a seven-joint FK model."""
    def __init__(self):
        path = Path(__file__).parent / "bundle" / "arm.xml"
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        self.idx = self.m.body(PALM).id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, self.m.nv))


def ease(t):
    return t * t * (3 - 2 * t)


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.q = self.arm.home()
        self.actions = None
        self.inspect = None

    def step(self, o):
        if self.actions is None:
            self.actions = self.plan(o["order"])
        event = o["events"]
        if self.inspect is None and event["registered"]:
            self.inspect = event["inspect"]
        return next(self.actions)

    def ik(self, point):
        return self.arm.ik((point - self.offset) * .001, ORIENTATION, self.q)

    def move(self, point, hand, count, phase, *, approach=False):
        """One target per callback. Never skip ahead after a delayed callback."""
        origin = self.p
        start = self.q[7:].copy()
        if approach:
            arm0 = self.q[:7].copy()
            arm1 = self.ik(point)
        moving = not np.array_equal(point, origin)
        for frame in range(1, count + 1):
            ratio = ease(frame / count)
            self.p = origin + ratio * (point - origin)
            self.q[7:] = start + ratio * (hand - start)
            if approach:
                self.q[:7] = arm0 + ratio * (arm1 - arm0)
            elif moving:
                self.q[:7] = self.ik(self.p)
            yield self.q.copy(), phase

    def plan(self, order):
        # Plan about the midpoint of the two sample origins, internally in mm.
        stands = np.asarray(order["stands"]) * 1000
        center = stands.mean(axis=0)
        _, depth, height = np.asarray(order["drawings"][0][0][1]) * 1000
        self.offset, opened, touch, hold = grasp(depth)
        pick = np.array([center[0], center[1], center[4] + height / 2])
        high = pick + [0., 0., 80.]
        scan = high.copy()
        scan[1] = 1000 * order["scan"][1]

        self.p = high
        yield from self.move(high, opened, 50, "approach", approach=True)
        yield from self.move(pick, opened, 48, "down")
        yield from self.move(pick, opened, 10, "settle")
        yield from self.move(pick, touch, 23, "pinch")
        yield from self.move(pick, hold, 15, "preload")
        yield from self.move(pick, hold, 8, "grip")
        yield from self.move(high, hold, 46, "lift")
        yield from self.move(scan, hold, 60, "forward")
        yield from self.move(scan, hold, 50, "scan")
        while self.inspect is None:
            yield self.q.copy(), "scan"

        # Color and stand indices coincide in the public C2 layout.
        i = order["colors"].index(self.inspect)
        dx = center[0] - stands[i, 0]
        side = np.sign(dx)  # from the test item toward the retained item
        test = np.asarray(order["bins"]["test"]) * 1000
        release = np.asarray(order["bins"]["release"]) * 1000
        first = np.array([test[0] + dx, test[1], test[4] + 54.])
        # The unsupported outer end rotates downward around the pinch.
        second = np.array([release[0] - dx + side * 9., release[1], release[4] + 66.])

        # Increase the preload deflection on the retained pinch by 40% as
        # the other finger opens. This limits passive roll in the single grasp.
        single = hold + .4 * (hold - touch)
        joint = 6 + 2 * i
        single[joint:joint + 2] = opened[joint:joint + 2]
        yield from self.move(first, hold, 95, "to_test")
        yield from self.move(first, hold, 10, "settle")

        # Start separating laterally as the selected finger unloads. This keeps
        # the retained block off the first block when the latter touches down.
        for k in range(1, 20):
            opening = ease(min(1., k / 12))
            retreat = ease(np.clip((k - 3) / 13, 0., 1.))
            self.p = first + retreat * np.array([25. * side, -3., 0.])
            self.q[:7] = self.ik(self.p)
            self.q[7:] = hold + opening * (single - hold)
            yield self.q.copy(), "first"

        clear = first + [36. * side, 0., 75.]
        yield from self.move(clear, single, 33, "clear")
        yield from self.move(clear, single, 11, "test")
        yield from self.move(second, single, 94, "to_release")
        yield from self.move(second, single, 10, "settle")
        yield from self.move(second, opened, 14, "second")
        yield from self.move(second, opened, 30, "release")
        yield from self.move(second + [0., 0., 120.], opened, 50, "withdraw")
        while True:
            yield self.q.copy(), "done"
