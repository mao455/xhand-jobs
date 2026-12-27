"""C3. Two independent pinches, with the red pinch closed during the exchange.

Runtime inputs: the public work order at startup. Advance one path sample per
callback. A delayed callback stretches the path instead of skipping samples.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

import robot

BUNDLE = Path(__file__).resolve().parent / "bundle"


class Arm(robot.Robot):
    """Use the supplied damped Jacobian IK on a mesh-free kinematic model."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / "arm.xml"))
        self.d = mj.MjData(self.m)
        self.idx = self.m.body(robot.PALM).id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, 19))


def select_grasp(table, size):
    """Read the geometric calibration at the specified cross section in metres."""
    width, depth = (round(1000 * a, 6) for a in size[:2])
    key = f"{width:g}x{depth:g}"
    if key in table:
        return tuple(map(np.asarray, table[key]))

    # Interpolate finger angles if a drawing falls between calibration sizes.
    # All anchors use the same palm pose relative to the right block.
    x = (width - 28) * 0.5
    y = (depth - 36) * 0.5
    pose = table["30x38"][:2]
    angles = np.zeros((2, 12))
    for i in range(3):
        for j in range(3):
            weight = max(0, 1 - abs(x - i)) * max(0, 1 - abs(y - j))
            angles += weight * np.array(table[f"{28+2*i}x{36+2*j}"][2:])
    return np.array(pose[0]), np.array(pose[1]), *angles


class Plan:
    """p is the nominal top centre of the part held by ring and little finger."""

    def __init__(self, r, order, grasp):
        self.r = r
        self.arm = r.home()[:7]
        self.hand = r.home()[7:]
        self.p = None
        self.order = order
        self.offset, self.R, self.pre, self.closed = grasp
        # Keep the thumb, index and middle finger targets unchanged.
        self.exchange = np.r_[self.closed[:8], self.pre[8:]]

    def move(self, phase, n, p=None, h=None):
        """Half-cosine interpolation over n commands, seeded from the last IK."""
        p0, h0, q0 = self.p, self.hand, self.arm
        if h is None:
            h = h0
        if p is None:
            p = p0
        if p0 is None:
            # Initial alignment in joint space, with the hand still up high.
            q1 = self.r.ik(p - self.offset, self.R, q0)
        for i in range(1, n + 1):
            u = .5 - .5 * np.cos(np.pi * i / n)
            if p0 is None:
                self.p = p
                self.arm = q0 + (q1 - q0) * u
            else:
                self.p = p0 + (p - p0) * u
                self.arm = self.r.ik(self.p - self.offset, self.R, self.arm)
            self.hand = h0 + (h - h0) * u
            yield np.r_[self.arm, self.hand], phase

    def run(self):
        stands, bins = self.order["stands"], self.order["bins"]
        height = self.order["drawings"][0][0][1][2]

        def top(fixture):
            return np.r_[fixture[:2], fixture[4] + height]

        start = top(stands[1])
        blue = top(bins["return"])
        # Give the lower edge of the suspended red block more clearance.
        green = top(stands[2]) + [-.0028, 0, 0]
        end = top(bins["goal"]) + [.016, 0, 0]

        yield from self.move("align", 55, start + [0, 0, .065], self.pre)
        yield from self.move("approach", 40, start)
        yield from self.move("settle", 10)
        yield from self.move("close", 24, h=self.closed)
        yield from self.move("hold", 8)
        yield from self.move("rise", 36, start + [0, 0, .050])
        yield from self.move("carry1", 74, blue + [0, 0, .086])

        # Unload the right pinch before pulling left. The small simultaneous
        # lift keeps red clear of the return lip as blue falls into the tray.
        yield from self.move("lower", 40, blue + [0, 0, .032])
        unload = self.closed + .067 * (self.exchange - self.closed)
        yield from self.move("release", 4, h=unload)
        yield from self.move("separate", 20, blue + [-.05, 0, .043], self.exchange)
        yield from self.move("clear", 38, blue + [-.05, 0, .088])
        yield from self.move("shift", 65, green + [0, 0, .052])
        yield from self.move("approach2", 36, green)
        yield from self.move("settle2", 10)
        yield from self.move("close2", 24, h=self.closed)
        yield from self.move("hold2", 8)
        yield from self.move("rise2", 36, green + [0, 0, .050])
        yield from self.move("carry2", 80, end + [0, 0, .086])

        yield from self.move("lower2", 42, end + [0, 0, .012])
        yield from self.move("open", 24, h=self.pre)
        yield from self.move("withdraw", 50, end + [0, 0, .112])
        while True:
            yield np.r_[self.arm, self.hand], "done"


class Policy:
    streams = ()

    def __init__(self):
        self.r = Arm()
        self.pinches = json.loads((BUNDLE / "pinches.json").read_text())
        self.actions = None

    def step(self, o):
        if self.actions is None:
            order = o["order"]
            size = order["drawings"][0][0][1]
            self.actions = Plan(self.r, order, select_grasp(self.pinches, size)).run()
        return next(self.actions)
