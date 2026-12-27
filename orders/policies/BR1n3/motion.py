"""Cartesian three-finger pick and place. Positions in m, angles in rad."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot import Robot, rz, rx, DOWN

BUNDLE = Path(__file__).resolve().parent / 'bundle'


class Arm(Robot):
    """Use the public IK solver with just the chain up to the palm."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / 'arm.xml'))
        self.d = mj.MjData(self.m)
        self.idx = self.m.body('right_hand_link').id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, 7))


def ramp(n):
    for k in range(1, n + 1):
        x = k / n
        yield x*x*(3 - 2*x)


def segment(a, b, n, name):
    for u in ramp(n):
        yield a + (b-a)*u, name


def transit(a, b, name):
    # Cubic interpolation peaks at 1.5 times the average increment.
    n = max(64, int(42 * max(abs(a-b))))
    yield from segment(a, b, n, name)


class Motion:
    lever = .017        # Distance along the handle from the drawing origin.
    force = 4.0         # Nominal thumb preload in N before compliance losses.
    dz = .0005
    carry = .114        # Height of virtual scoop origin on the traverse.
    drop = .031
    opening = .00175    # Keep backs of middle and ring fingers inside the lip.

    def __init__(self):
        self.arm = Arm()
        data = json.loads((BUNDLE / 'grasp.json').read_text())
        self.rot = rx(data['pitch']) @ DOWN
        self.v = np.array(data['offset'])
        self.touch = np.array(data['pinch'])
        self.load = np.array(data['compliance'])

    def pick(self, start, pose, goal, check=None, attempt=0):
        center, yaw = pose
        Y = rz(yaw)
        R = Y @ self.rot
        # Negative palm offset converts desired tool poses to IK targets.
        lever = self.lever + .002*attempt
        offset = Y @ (np.array([lever, 0., self.dz]) - self.v)
        above = np.r_[center[:2], self.carry]
        dest = np.r_[goal[:2], self.carry]
        low = np.r_[goal[:2], self.drop]
        grip = self.touch + self.load*self.force
        free = self.touch.copy()
        free[1] -= .039
        free[[6, 8]] -= self.opening/.056
        free[[7, 9]] += self.opening/.056

        seed = self.arm.home()
        seed[6] -= yaw
        qa = self.arm.ik(above + offset, R, seed)
        high = np.r_[qa, free]

        def move(a, b, n, hand, name):
            for u in ramp(n):
                qa[:] = self.arm.ik(a + (b-a)*u + offset, R, qa)
                yield np.r_[qa, hand], name

        yield from transit(start, high, 'approach')
        yield from segment(high, high, 12, 'hover')
        yield from move(above, center, 63, free, 'descend')
        pre = np.r_[qa, free]
        hold = np.r_[qa, grip]
        yield from segment(pre, pre, 10, 'align')
        yield from segment(pre, hold, 25, 'close')
        yield from segment(hold, hold, 9, 'preload')
        if check is not None and not check():
            yield from segment(hold, pre, 22, 'reopen')
            yield from move(center, above, 63, free, 'retreat')
            return

        yield from move(center, above, 53, grip, 'lift')
        yield from move(above, dest, 113, grip, 'transfer')
        yield from move(dest, low, 53, grip, 'lower')
        hold = np.r_[qa, grip]
        off = np.r_[qa, free]
        yield from segment(hold, hold, 10, 'brake')
        yield from segment(hold, off, 18, 'release')
        yield from segment(off, off, 12, 'clear')
        yield from move(low, dest, 60, free, 'withdraw')
        end = np.r_[qa, free]
        yield from segment(end, end, 32, 'verify')
