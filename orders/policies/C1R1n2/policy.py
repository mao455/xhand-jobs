"""C1. Oppose the thumb and two fingertips across both stock pieces.

Move to a clearance pose, descend, collect the gap, preload, lift, translate,
lower, unload, open and withdraw. One trajectory sample per accepted call.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

PRELOAD_N = 3.0        # Servo bias. Surface compliance reduces the actual squeeze.
RELEASE_GAP = .009    # Nominal distance to tray floor before accounting for slip.
LIFT = .061           # Rise above stands, in metres.
OPEN_MM = 8.0         # Clearance per side, measured from the gap-free pose.
TIP_ANGLE = .15       # Rock the pair onto the tray from one edge, in radians.


def tip(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


class Arm:
    """Warm-started differential IK for the calibrated seven-axis chain."""

    def __init__(self, config):
        self.m = mj.MjModel.from_xml_string(config['chain'])
        self.d = mj.MjData(self.m)
        self.jac = np.empty((6, 7))
        self.q = self.d.qpos
        # Start on the elbow-up branch, close to the common approach pose.
        self.q[:] = [-.12, -.32, -.25, .78, -.12, 1.2, -.30]
        self.R = np.array(config['R'])
        self.reg = np.eye(6) * 1e-8
        self.e = np.empty(6)

    def solve(self, target):
        m, d, j, e = self.m, self.d, self.jac, self.e
        for _ in range(12):
            mj.mj_kinematics(m, d)
            e[:3] = target - d.xpos[-1]
            r = self.R @ d.xmat[-1].reshape(3, 3).T
            # The skew part gives axis * sin(angle) in the world frame.
            e[3:] = .5*(r[2, 1]-r[1, 2]), .5*(r[0, 2]-r[2, 0]), .5*(r[1, 0]-r[0, 1])
            if e @ e < 1e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, j[:3], j[3:], m.nbody-1)
            self.q[:] += j.T @ np.linalg.solve(j @ j.T + self.reg, e)
        return self.q.copy()


class Policy:
    streams = ()

    def __init__(self):
        self.config = json.loads((Path(__file__).parent/'bundle/grip.json').read_text())
        self.arm = Arm(self.config)
        self.index = 0
        self.n = 0

    def grasp(self, width):
        """Interpolate the geometric calibration for 28, 30 and 32 mm stock."""
        table = self.config['grasp']
        x = min(2., max(0., (width*1000 - 28.) / 2.))
        i = min(int(x), 1)
        t = x - i
        return tuple((1-t)*np.asarray(a) + t*np.asarray(b)
                     for a, b in zip(table[i], table[i+1]))

    def plan(self, order, start):
        w, _, h = order['drawings'][0][0][1]
        offset, contact, slide, press = self.grasp(w)
        a, b = order['stands']
        goal = order['bins']['goal']
        # Offset is palm-to-pinch centre expressed in world axes.
        src = np.array([(a[0]+b[0])/2, (a[1]+b[1])/2, a[4]+h/2])-offset
        high = src + [0., 0., .105]
        carry = src + [0., 0., LIFT]
        self.normal = self.arm.R
        self.offset = offset
        self.over = np.array([goal[0], goal[1], carry[2]+offset[2]])
        height = goal[4]+h/2+RELEASE_GAP+.85*w*TIP_ANGLE
        self.place = np.array([goal[0], goal[1], height])
        over = self.over-offset
        dst = self.place - tip(TIP_ANGLE) @ offset
        leave = dst + [0., 0., .130]
        # slide is rad/mm along the surface normal, press is rad/N of bias.
        wide = contact - OPEN_MM*slide
        near = contact - 3.*slide
        hold = contact + PRELOAD_N*press

        self.home = start[:7]
        self.approach = self.arm.solve(high)
        self.nodes = [
            ('start', 0, high, start[7:]),
            ('approach', 114, high, wide),
            ('descend', 60, src, wide),
            ('align', 14, src, wide),
            ('narrow', 15, src, near),
            ('close', 33, src, contact),
            ('load', 17, src, hold),
            ('grip', 8, src, hold),
            ('lift', 43, carry, hold),
            ('carry', 120, over, hold),
            ('lower', 55, dst, hold),
            ('settle', 12, dst, hold),
            # Open from the loaded pose in one stroke, clearing both sides
            # before the bases come to rest. Give the blocks time to settle.
            ('release', 5, dst, wide),
            ('rest', 25, dst, wide),
            ('retreat', 63, leave, wide),
        ]

    def step(self, o):
        if not self.index:
            self.plan(o['order'], np.array(o['cmd'], dtype=float, copy=True))
            self.index = 1
        if self.index >= len(self.nodes):
            return self.last, 'done'
        _, _, p0, h0 = self.nodes[self.index - 1]
        phase, ticks, p1, h1 = self.nodes[self.index]
        self.n += 1
        # Quintic ease-in/out keeps endpoint velocity and acceleration zero.
        # A late callback stretches the motion without skipping targets.
        u = self.n / ticks
        s = u*u*u*(10+u*(-15+6*u))
        if self.index == 1:
            arm = self.home + s*(self.approach-self.home)
        elif phase == 'lower':
            rot = tip(TIP_ANGLE*s)
            self.arm.R = rot @ self.normal
            center = self.over + s*(self.place-self.over)
            arm = self.arm.solve(center - rot @ self.offset)
        else:
            arm = self.arm.solve(p0+s*(p1-p0))
        self.last = np.concatenate((arm, h0+s*(h1-h0)))
        if self.n == ticks:
            self.n = 0
            self.index += 1
        return self.last, phase
