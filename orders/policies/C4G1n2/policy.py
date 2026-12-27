"""C4. Pick the row as one package with an opposed three-finger pinch."""

from pathlib import Path

import mujoco as mj
import numpy as np


class Arm:
    """Small FK/Jacobian model containing only the arm up to the palm."""

    def __init__(self):
        path = Path(__file__).resolve().parent / "bundle" / "chain.xml"
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        self.palm = self.model.body("right_hand_link").id
        self.jac = np.empty((6, 7))
        self.damping = 1e-7 * np.eye(6)

    def solve(self, position, rotation, seed):
        m, d, i, jac = self.model, self.data, self.palm, self.jac
        q = d.qpos
        q[:] = seed
        err = np.empty(6)
        for _ in range(35):
            mj.mj_kinematics(m, d)
            err[:3] = position - d.xpos[i]
            # Axial vector of the skew part of the relative rotation.
            r = rotation @ d.xmat[i].reshape(3, 3).T
            err[3:] = (r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
            err[3:] *= 0.5
            if err @ err < 1e-19:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], i)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping, err)
            q[:] += dq / max(1.0, np.max(np.abs(dq)) / 0.25)
        return q.copy()


def blend(t, start, duration):
    """Quintic interpolation with zero velocity and acceleration at both ends."""
    x = min(1.0, max(0.0, (t - start) / duration))
    return x**3 * (10.0 + x * (-15.0 + 6.0 * x))


class Policy:
    streams = ()
    OPEN = -10.0
    CLOSED = 2.6

    def __init__(self):
        self.arm = Arm()
        self.tick = 0

    def _fingers(self, closure):
        # Horizontal pad travel in mm per radian near the grasp.
        # Two fingers share the force opposing the thumb. The ring finger
        # starts slightly farther back to align both distal pads in x.
        thumb = 0.1476 + (closure - self.extra_half_width) / 87.0
        middle = 0.978 + (0.6 * closure - self.extra_half_width) / 86.0
        return np.array([
            1.675, thumb, 0.57,
            0.0, 0.85, 0.47,
            middle, 0.55,
            middle - 0.032, 0.55,
            0.85, 0.47,
        ])

    def _plan(self, order, home):
        self.home = np.array(home, dtype=float)
        # Packed width excludes the two gaps between stands.
        width = sum(shape[0][1][0] for shape in order["drawings"])
        self.extra_half_width = 500.0 * (width - 0.069)

        # Thumb on -x, middle/ring on +x. The low contact line lets the
        # outer blocks slide inward on the stands before they can tip.
        c, s = np.cos(0.38), np.sin(0.38)
        self.rotation = np.array([[0, -s, -c], [1, 0, 0], [0, -c, s]])
        sx, sy, _, _, top = order["stands"][1]
        gx, gy, _, _, floor, _ = order["bins"]["goal"]
        offset = np.array([-0.05565, 0.006, 0.0])
        self.pick = np.array([sx, sy, top + 0.1415]) + offset
        self.place = np.array([gx, gy, floor + 0.149]) + offset
        self.above = self.pick + [0, 0, 0.115]
        self.depart = self.pick + [0, 0, 0.055]
        self.arrive = self.place.copy()
        self.arrive[2] = self.depart[2]
        self.seed = self.arm.solve(self.above, self.rotation, self.home[:7])
        self.ready = np.concatenate((self.seed, self._fingers(self.OPEN)))

    def _path(self, t):
        if t < 2.55:
            p = self.above + (self.pick - self.above) * blend(t, 1.55, 0.94)
            return p, self.OPEN, "descend"
        if t < 3.03:
            gap = self.OPEN + (self.CLOSED - self.OPEN) * blend(t, 2.55, 0.48)
            return self.pick, gap, "close"
        if t < 3.79:
            p = self.pick + (self.depart - self.pick) * blend(t, 3.09, 0.70)
            return p, self.CLOSED, "lift"
        if t < 5.79:
            p = self.depart + (self.arrive - self.depart) * blend(t, 3.79, 2.00)
            return p, self.CLOSED, "carry"
        if t < 6.71:
            p = self.arrive + (self.place - self.arrive) * blend(t, 5.79, 0.85)
            return p, self.CLOSED, "lower"
        if t < 7.23:
            gap = self.CLOSED + (self.OPEN - self.CLOSED) * blend(t, 6.71, 0.42)
            return self.place, gap, "release"
        p = self.place + [0, 0, 0.13 * blend(t, 7.23, 1.00)]
        return p, self.OPEN, "retreat" if t < 8.26 else "done"

    def step(self, o):
        if self.tick == 0:
            self._plan(o["order"], o["cmd"])
        # Advance one waypoint per callback. A delayed call extends the
        # preceding hold instead of causing a larger position increment.
        t = self.tick / 60.0
        self.tick += 1
        if t < 1.55:
            action = self.home + (self.ready - self.home) * blend(t, 0.0, 1.5)
            return action, "orient"
        p, closure, phase = self._path(t)
        self.seed = self.arm.solve(p, self.rotation, self.seed)
        return np.concatenate((self.seed, self._fingers(closure))), phase
