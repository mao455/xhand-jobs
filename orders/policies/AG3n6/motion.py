import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def rx(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rz(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


DOWN = np.array([[-1.0, 0, 0], [0, 0, -1], [0, -1, 0]])
HOME = np.array([-0.153, 0.136, -0.425, 1.26, 0.062, 1.138, -2.17])


class Arm:
    def __init__(self):
        self.m = m = mj.MjModel.from_binary_path(
            str(Path(__file__).resolve().parent / "bundle/arm.mjb")
        )
        self.d = d = mj.MjData(m)
        self.i = m.body("right_hand_link").id
        self.pos = d.xpos[self.i]
        self.rot = d.xmat[self.i].reshape(3, 3)
        self.J = np.zeros((6, 19))
        self.q = d.qpos[:7]
        self.lo, self.hi = m.jnt_range[:7].T
        self.I = np.eye(6)

    def fk(self, q):
        self.q[:] = q[:7]
        mj.mj_kinematics(self.m, self.d)
        return self.pos.copy(), self.rot.copy()

    def ik(self, p, R, seed=HOME, n=32):
        m, d, q = self.m, self.d, self.q
        q[:] = seed[:7]
        A = self.J[:, :7]
        e = np.empty(6)
        for _ in range(n):
            mj.mj_kinematics(m, d)
            e[:3] = p - self.pos
            r = R @ self.rot.T
            e[3:] = [
                (r[2, 1] - r[1, 2]) * 0.5,
                (r[0, 2] - r[2, 0]) * 0.5,
                (r[1, 0] - r[0, 1]) * 0.5,
            ]
            if r.trace() < 0.5:
                e[3:] = Rotation.from_matrix(r).as_rotvec()
            if e @ e < 1e-13:
                return q.copy()
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, self.J[:3], self.J[3:], self.i)
            h = A.T @ np.linalg.solve(A @ A.T + self.I * 1e-6, e)
            q[:] = np.clip(
                q + h / max(1.0, abs(h).max() / 0.35), self.lo + 0.025, self.hi - 0.025
            )
        return None

    def check(self, q):
        self.d.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        return [(c.geom.copy(), c.dist) for c in self.d.contact]


PINCH = json.loads(
    (Path(__file__).resolve().parent / "bundle/pinches.json").read_text()
)


class Grasp:
    def __init__(self, arm, w):
        self.w = w
        a, b, c, e, f, g, x, y, z = PINCH[str(w)]
        self.angle = a
        self.rel = np.array([x, y, z]) * 0.001
        self.neutral = h = np.array([b, c, e, 0, f, g] + [0.012] * 6)
        d = arm.d
        arm.check(np.r_[HOME, h])
        R = arm.rot @ rx(-a)
        self.force = np.zeros(12)
        self.opening = np.zeros(12)
        for sign, geom in [(1, 23), (-1, 30)]:
            j = arm.m.geom_bodyid[geom]
            point = arm.pos + R @ (self.rel + [0, -0.012, sign * w * 0.0005])
            mj.mj_jac(arm.m, d, arm.J[:3], None, point, j)
            J = R.T @ arm.J[:3, 7:]
            k = arm.m.actuator_gainprm[7:, 0]
            u = J[2] * (-sign) / k
            self.force += u
            self.opening -= u * 0.001 / abs(J[2] @ u)


class Unreachable(Exception):
    pass


def smooth(n):
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    return t * t * (3.0 - 2.0 * t)


class ArmPath:
    def __init__(self, arm, cmd):
        self.arm = arm
        self.cmd = np.asarray(cmd)
        self.frames = []

    def add(self, q, phase):
        delta = abs(np.diff(np.vstack((self.cmd, q)), axis=0))
        if delta[:, :7].max() > 0.046 or delta[:, 7:].max() > 0.079:
            raise Unreachable("rate")
        self.frames.extend((v, phase) for v in q)
        self.cmd = q[-1]

    def joint(self, q, phase, n=40):
        delta = q - self.cmd
        n = max(n, int(max(abs(delta[:7]).max() * 41, abs(delta[7:]).max() * 25)) + 1)
        self.add(self.cmd + smooth(n) * delta, phase)

    def pause(self, n, phase):
        self.frames.extend([(self.cmd, phase)] * n)

    def solve(self, pos, R, seed):
        q = self.arm.ik(pos, R, seed)
        if q is None:
            raise Unreachable("ik")
        return q

    def line(self, xyz, R, n, phase):
        start = self.arm.fk(self.cmd)[0]
        ts = np.linspace(0.0, 1.0, max(4, int(np.linalg.norm(xyz - start) / 0.012) + 2))
        knots = [self.cmd[:7]]
        for t in ts[1:]:
            knots.append(self.solve(start + t * (xyz - start), R, knots[-1]))
        spline = CubicSpline(ts, np.array(knots))
        q = spline(smooth(n).ravel())
        self.add(np.column_stack([q, np.tile(self.cmd[7:], (n, 1))]), phase)

    def high(self, xyz, R, h, yaw, phase, n=60):
        seed = HOME.copy()
        seed[6] -= yaw
        q = self.solve(xyz, R, seed)
        for t in np.linspace(0.0, 1.0, 13):
            v = t * np.r_[q, h] + (1.0 - t) * self.cmd
            if self.arm.check(v):
                raise Unreachable("self")
            d = self.arm.d
            if d.geom_xpos[[23, 24, 30, 32, 36, 38, 42, 44, 48, 50], 2].min() < 0.087:
                raise Unreachable("low")
        self.joint(np.r_[q, h], phase, n)


def plan_pick(arm, cmd, c, dest):
    g = c.g
    W = rz(c.yaw) @ DOWN
    R = W @ rx(g.angle)
    p = c.tip - W @ g.rel
    high = p.copy()
    high[2] = 0.131 + g.rel[1]
    opened = g.neutral + g.opening * c.opening
    grip = g.neutral + g.force * 3.0
    path = ArmPath(arm, cmd)
    path.high(high, R, opened, c.yaw, "approach")
    path.line(p + [0, 0, 0.028], R, 39, "align")
    path.line(p, R, 31, "descend")
    path.pause(9, "center")
    path.joint(np.r_[path.cmd[:7], grip], "pinch", 14)
    path.pause(7, "pinch")
    path.line(high, R, 53, "lift")
    path.pause(9, "verify")
    k = len(path.frames)
    release = np.r_[dest, 0.053] - W @ g.rel
    carry = release.copy()
    carry[2] = high[2]
    path.high(carry, R, grip, c.yaw, "transfer", 79)
    path.line(release, R, 43, "place")
    path.pause(10, "place")
    path.joint(np.r_[path.cmd[:7], g.neutral + g.opening * 3.5], "release", 13)
    path.pause(5, "release")
    path.line(carry, R, 36, "retreat")
    path.pause(12, "inspect")
    return path.frames[:k], path.frames[k:]


DRAG_HAND = np.array([0.14, 0, 0.3, 0, 1.36, 0.27] + [0.012] * 6)
DRAG_REL = np.array([0.0265, 0.12799422, -0.09157265])


def plan_drag(arm, cmd, start, vec, yaw, depth=0.00135):
    W = rz(yaw) @ DOWN
    R = W @ rx(0.22)
    p = start - W @ DRAG_REL
    high = p.copy()
    high[2] = 0.134 + DRAG_REL[1]
    path = ArmPath(arm, cmd)
    path.high(high, R, DRAG_HAND, yaw, "approach-drag")
    path.line(p + [0, 0, 0.010], R, 44, "drag-align")
    p[2] -= depth
    path.line(p, R, 28, "preload")
    path.pause(5, "preload")
    path.line(p + vec, R, 64, "drag")
    path.line(p + vec + [0, 0, 0.013], R, 22, "unload")
    path.line(high + vec, R, 44, "retreat")
    path.pause(18, "inspect")
    return path.frames
