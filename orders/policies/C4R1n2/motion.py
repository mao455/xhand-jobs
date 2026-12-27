"""Kinematics of the calibrated arm and a 60 Hz pick, carry and release."""
from pathlib import Path

import mujoco as mj
import numpy as np

BASE = Path(__file__).resolve().parent / "bundle"


class Arm:
    """Small kinematic model. The last body is the palm origin."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BASE / "arm.xml"))
        self.d = mj.MjData(self.m)
        self.J = np.zeros((6, 7))
        self.err = np.zeros(6)
        self.reg = np.eye(6) * 1e-6

    def solve(self, xyz, rotation, seed):
        """Damped least squares, warm-started from the preceding waypoint."""
        m, d, J, e = self.m, self.d, self.J, self.err
        d.qpos[:] = seed[:7]
        for _ in range(25):
            mj.mj_kinematics(m, d)
            e[:3] = xyz - d.xpos[-1]
            # The antisymmetric part gives axis * sin(angle) in world axes.
            A = rotation @ d.xmat[-1].reshape(3, 3).T
            e[3] = (A[2, 1] - A[1, 2]) * .5
            e[4] = (A[0, 2] - A[2, 0]) * .5
            e[5] = (A[1, 0] - A[0, 1]) * .5
            if e @ e < 1e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], m.nbody - 1)
            dq = J.T @ np.linalg.solve(J @ J.T + self.reg, e)
            d.qpos[:] += dq / max(1., np.max(abs(dq)) / .24)
        if e @ e > 1e-10 or A.trace() < 2.99:
            raise ValueError("Unreachable C4 palm pose")
        return d.qpos.copy()


def ease(t):
    return t * t * (3 - 2 * t)


def path(order, home, grasp):
    """Yield one absolute joint target per call. A slow callback pauses the path."""
    arm = Arm()
    pitch, offset_mm, pre, touch, hold = grasp
    c, s = np.cos(pitch), np.sin(pitch)
    # Top grasp rotated -90 degrees about z. Thumb on the low-x side.
    rotation = np.array([[0., s, -c], [1., 0., 0.], [0., -c, -s]])
    x, y, _, _, z = order["stands"][1]
    tx, ty, _, _, tz, _ = order["bins"]["goal"]
    pick = np.array([x, y, z]) - offset_mm * .001
    # The blocks slip down very slightly in transit. Allow 6 mm at release.
    end = pick + np.array([tx - x, ty - y, tz - z + .006])
    palm = pick + [0., 0., .105]
    a = arm.solve(palm, rotation, [-.1, .12, -.3, 1., -.1, 1.4, -.3])
    q = np.concatenate([a, pre])
    for i in range(1, 71):
        yield home + (q - home) * ease(i / 70), "align"

    def move(dest, n, phase):
        nonlocal palm
        for i in range(1, n + 1):
            xyz = palm + (dest - palm) * ease(i / n)
            q[:7] = arm.solve(xyz, rotation, q)
            yield q.copy(), phase
        palm = dest

    def fingers(target, n, phase):
        init = q[7:].copy()
        for i in range(1, n + 1):
            q[7:] = init + (target - init) * ease(i / n)
            yield q.copy(), phase

    def wait(n, phase):
        for _ in range(n):
            yield q.copy(), phase

    yield from move(pick, 57, "descend")
    yield from wait(16, "settle")
    yield from fingers(touch, 36, "squeeze")
    yield from fingers(hold, 15, "load")
    yield from wait(8, "load")
    top = pick + [0., 0., .058]
    yield from move(top, 43, "lift")
    yield from move(np.array([*end[:2], top[2]]), 150, "carry")
    yield from move(end, 65, "lower")
    yield from wait(15, "lower")
    # Open directly to leave a small gap between adjacent blocks on landing.
    yield from fingers(pre, 8, "release")
    yield from wait(27, "settling")
    yield from move(end + [0., 0., .13], 62, "withdraw")
    yield from wait(60, "done")
