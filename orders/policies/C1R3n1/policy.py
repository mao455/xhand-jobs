"""C1 opposed grasp controller. SI units. No station model is loaded."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

BUNDLE = Path(__file__).resolve().parent / "bundle"


class Arm:
    """Seven joint position IK, seeded by the preceding command."""
    def __init__(self, R):
        self.R = R
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / "arm.xml"))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body("right_hand_link").id
        self.J = np.zeros((6, 7))
        self.regularizer = 1.e-7 * np.eye(6)

    def solve(self, position, seed):
        m, d, i, J = self.m, self.d, self.palm, self.J
        d.qpos[:] = seed
        e = np.empty(6)
        for _ in range(24):
            mj.mj_kinematics(m, d)
            e[:3] = position - d.xpos[i]
            e[3:] = Rotation.from_matrix(self.R @ d.xmat[i].reshape(3, 3).T).as_rotvec()
            if e @ e < 1.e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            dq = J.T @ np.linalg.solve(J @ J.T + self.regularizer, e)
            d.qpos[:] += dq / max(1., abs(dq).max() / .25)
        return d.qpos.copy()


def smooth(s):
    """Unit quintic with zero speed and acceleration at each end."""
    return s**3 * (10 + s * (-15 + 6*s))


def grip_for_width(grips, width):
    """Knots from mesh fitting. Interpolate between adjacent stock sizes."""
    mm = round(1000 * width, 6)
    if mm in (28, 30, 32):
        return {k: np.array(v) for k, v in grips[str(int(mm))].items()}
    low = 28 if mm < 30 else 30
    a, b = grips[str(low)], grips[str(low + 2)]
    t = np.clip((mm - low) / 2, 0., 1.)
    return {k: (1.-t)*np.array(a[k]) + t*np.array(b[k]) for k in a}


def locate_pair(geometry, order, size):
    # The order treats both identically. No need to assign colors or rely on
    # the order of anonymous geometry entries. Only the static first view is used.
    parts = [obj['p'] for obj in geometry
             if len(obj['boxes']) == 1 and
             np.allclose(2*np.array(obj['boxes'][0]['half']), size, atol=1.e-5)]
    if len(parts) == 2:
        return np.mean(parts, axis=0)
    return np.mean([[s[0], s[1], s[4]+size[2]/2] for s in order['stands']], axis=0)


class Policy:
    """Compress the two outside faces between thumb and middle/ring fingers."""
    streams = ('geometry',)
    force = 3.          # nominal thumb preload (N) via position offsets
    height = .003       # contact height relative to the block centers
    rise = .047         # lift before crossing
    clearance = .004    # nominal air gap above goal floor before opening
    travel = 150        # callbacks, not elapsed wall time

    def __init__(self):
        self.data = json.loads((BUNDLE / 'grasp.json').read_text())
        self.arm = Arm(np.array(self.data["rotation"]))
        self.plan = None

    def step(self, o):
        # Advance exactly one command on each invocation, even after a delay.
        if self.plan is None:
            if o['geometry'] is None:
                return np.array(o['cmd']), 'observe'
            order = o['order']
            size = order['drawings'][0][0][1]
            center = locate_pair(o['geometry'], order, size)
            self.plan = self.sequence(center, order['bins']['goal'], size, np.array(o['cmd']))
        return next(self.plan)

    def sequence(self, center, goal, size, home):
        w, _, h = size
        grip = grip_for_width(self.data['grips'], w)
        # The contact center offset is expressed before the +90 degree yaw.
        x, y, z = grip['offset']
        pick = center + np.array([y, -x, self.height-z])
        high = pick + [0., 0., .11]
        lift = pick + [0., 0., self.rise]
        carry = np.array([goal[0]+y, goal[1]-x, lift[2]])
        place = np.array([carry[0], carry[1], goal[4]+h/2+self.height-z+self.clearance])
        opened = grip['opened']
        touch = grip['touch']
        grasp = touch + self.force*grip['slope']
        # Turn the wrist only in free space. Keep that orientation to the end.
        arm = self.arm.solve(high, home[:7])
        pre = np.r_[arm, opened]
        for i in range(1,85):
            yield home + smooth(i/84)*(pre-home), 'approach'

        position, hand = high, opened
        for phase, target, fingers, ticks in [
            ('descend', pick, opened, 64),
            ('align', pick, opened, 14),
            ('close', pick, touch, 38),
            ('squeeze', pick, grasp, 18),
            ('settle', pick, grasp, 12),
            ('lift', lift, grasp, 48),
            ('carry', carry, grasp, self.travel),
            ('lower', place, grasp, 65),
            ('steady', place, grasp, 14),
            ('release', place, opened, 32),
            ('clear', place, opened, 15),
            ('retreat', carry + [0., 0., .050], opened, 64),
        ]:
            for i in range(1, ticks+1):
                t = smooth(i/ticks)
                if target is not position:
                    arm = self.arm.solve(position + t*(target-position), arm)
                yield np.r_[arm, hand + t*(fingers-hand)], phase
            position, hand = target, fingers
        while True:
            yield np.r_[arm, opened], 'done'
