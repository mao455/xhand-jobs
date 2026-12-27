"""C2. A shared thumb with independently releasable middle and ring fingers."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

BUNDLE = Path(__file__).resolve().parent / "bundle"


def tilt_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Arm:
    """Local IK for the commanded palm frame. The model only has seven hinges."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_string((BUNDLE / "arm.xml").read_text())
        self.d = mj.MjData(self.m)
        self.jac = np.empty((6, 7))
        self.reg = np.eye(6) * 1e-6

    def ik(self, xyz, rotation, seed):
        q = self.d.qpos
        q[:] = seed[:7]
        # Adjacent targets have small orientation differences. The skew part
        # gives a local world-frame axis error for the rotational Jacobian.
        for _ in range(12):
            mj.mj_kinematics(self.m, self.d)
            E = rotation @ self.d.xmat[-1].reshape(3, 3).T
            err = np.empty(6)
            err[:3] = xyz - self.d.xpos[-1]
            err[3:] = [(E[2, 1] - E[1, 2]) * .5,
                       (E[0, 2] - E[2, 0]) * .5,
                       (E[1, 0] - E[0, 1]) * .5]
            if err @ err < 1e-18:
                break
            mj.mj_comPos(self.m, self.d)
            J = self.jac
            mj.mj_jacBody(self.m, self.d, J[:3], J[3:], self.m.nbody - 1)
            q += J.T @ np.linalg.solve(J @ J.T + self.reg, err)
        return q.copy()


class Policy:
    streams = ()
    # Each pair is indexed by which stand supplies the FIRST delivery.
    # Offsets compensate for rotation and travel after finger opening.
    test_z = (.116, .120)
    release_z = (.084, .054)
    bias = (.047, .027)
    shift = (.030, .018)
    tilt = (.09, 0.)
    wait = 105

    def __init__(self):
        self.arm = Arm()
        self.table = json.loads((BUNDLE / "grips.json").read_text())
        self.plan = None
        self.angle = self.next_angle = 0.

    def moves(self, order):
        """Yield duration in decisions, palm position, hand set point and phase."""
        x, y, _, _, top = np.mean(order["stands"], axis=0)
        _, width, height = order["drawings"][0][0][1]
        row = self.table[str(round(width * 1000))]
        self.R, offset, pre, touch, both, left_open, right_open = map(np.array, row)

        # offset runs from the palm to the midpoint of the two workpieces.
        pick = np.array([x, y, top + height * .5]) - offset
        above = np.array([x, y, .175]) - offset
        lift = np.array([x, y, .125]) - offset
        scan = np.array([x, order["scan"][1], .125]) - offset
        yield 42, above, pre, "prepare"
        yield 37, pick, pre, "lower"
        yield 9, pick, pre, "settle"
        yield 15, pick, touch, "align"
        yield 12, pick, both, "press"
        yield 6, pick, both, "press"
        yield 28, lift, both, "lift"
        yield 42, scan, both, "scan"
        while not self.events.get("registered"):
            yield 1, scan, both, "scan"
        index = order["colors"].index(self.events["inspect"])
        yield 6, scan, both, "registered"

        # Rotate the palm about the selected sample. Its opposing finger
        # opens while the thumb sheds only that sample's preload.
        keep = (left_open, right_open)[index]
        dx = x - order["stands"][index][0]
        bx, by = order["bins"]["test"][:2]
        self.next_angle = self.tilt[index]
        aim = np.array([bx + self.bias[index], by + self.shift[index], self.test_z[index]])
        first = aim - tilt_y(self.next_angle) @ (offset - [dx, 0, 0])
        yield 54, first, both, "test"
        yield 8, first, both, "test"
        yield 11, first, keep, "selective_open"
        yield self.wait, first, keep, "retain"

        # Cross the walls at carrying height. The left sample stays upright
        # in the hand, so it can be lowered further inside the second bin.
        bx, by = order["bins"]["release"][:2]
        last = np.array([bx - dx, by, self.release_z[index]]) - offset
        self.next_angle = 0.
        yield 69, last + [0, 0, .084 - self.release_z[index]], keep, "release"
        if index == 1:
            yield 22, last, keep, "release"
        yield 10, last, keep, "release"
        yield 13, last, pre, "open"
        yield 10, last, pre, "open"
        yield 35, last + [0, 0, .11], pre, "withdraw"
        while True:
            yield 60, last + [0, 0, .11], pre, "done"

    def step(self, o):
        self.events = o["events"]
        if self.plan is None:
            self.plan = self.moves(o["order"])
            self.remaining = 0
            self.position = None
        if not self.remaining:
            self.n, self.dest, self.hand, self.phase = next(self.plan)
            self.remaining = self.n
            self.start = np.array(o["cmd"])
            self.static = np.array_equal(self.position, self.dest)
            if self.position is None:
                self.approach = self.arm.ik(self.dest, self.R, self.start)

        # Advance one interpolation sample per actual decision, including
        # after a delayed callback. The first high approach uses joint space.
        self.remaining -= 1
        t = 1. - self.remaining / self.n
        u = t * t * (3. - 2. * t)
        target = self.start.copy()
        if self.position is None:
            target[:7] += u * (self.approach - self.start[:7])
        elif not self.static:
            point = self.position + u * (self.dest - self.position)
            rotation = self.R
            if self.angle or self.next_angle:
                rotation = tilt_y(self.angle + u * (self.next_angle - self.angle)) @ rotation
            target[:7] = self.arm.ik(point, rotation, o["cmd"])
        target[7:] += u * (self.hand - self.start[7:])
        if self.remaining == 0:
            self.position = self.dest
            self.angle = self.next_angle
        return target, self.phase
