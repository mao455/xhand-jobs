"""Calibrated inverse kinematics and pick-and-place motion, at 60 Hz."""
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

BUNDLE = Path(__file__).resolve().parent / 'bundle'


def rz(yaw):
    s, c = np.sin(yaw), np.cos(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def preset():
    data = json.loads((BUNDLE / 'hand.json').read_text())
    return tuple(np.asarray(data[k]) for k in ('tilt', 'offset', 'open', 'contact', 'delta'))


class IK:
    """Damped least squares for the palm, on a local seven-joint chain."""
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / 'ik.xml'))
        self.d = mj.MjData(self.m)
        self.body = self.m.body('right_hand_link').id
        self.j = np.empty((6, 7))
        self.reg = 1e-7 * np.eye(6)

    def solve(self, seed, pos, R):
        m, d, i, J = self.m, self.d, self.body, self.j
        q = d.qpos
        q[:] = seed[:7]
        for _ in range(30):
            mj.mj_kinematics(m, d)
            rotation = Rotation.from_matrix(R @ d.xmat[i].reshape(3, 3).T)
            error = np.concatenate((pos - d.xpos[i], rotation.as_rotvec()))
            if error @ error < 1.e-15:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            step = J.T @ np.linalg.solve(J @ J.T + self.reg, error)
            q += step / max(1., np.max(abs(step)) / .24)
        return q.copy()


def ramp(n):
    """Cubic easing with zero endpoint speed."""
    for k in range(1, n+1):
        u = k / n
        yield u*u*(3. - 2.*u)


def execute(ik, start, pose, goal, hand=None, force=5., reach=.021, high=.0035):
    """Yield one absolute command per call. No path samples are skipped on delays."""
    tilt, offset, opened, contact, dq = preset() if hand is None else hand
    hold = contact + force * dq
    center, yaw = pose
    Z = rz(yaw)
    R = Z @ tilt
    # Offset along the handle from the scoop origin, then back to the palm.
    delta = Z[:, 0] * reach - Z @ offset
    pickup = center + delta + [0, 0, high]
    put = np.array([goal[0], goal[1], .032]) + delta
    above = pickup.copy()
    above[2] = .115 - offset[2]
    over = put.copy()
    over[2] = above[2]

    # Use the same wrist branch for both sides of the yaw wrap at pi.
    angle = (yaw + np.pi/2) % (2*np.pi) - np.pi/2
    guess = np.array([.1, .2, -.4, 1., .3, .8, -2. - angle])
    q = ik.solve(guess, above, R)
    dest = np.concatenate((q, opened))
    for t in ramp(max(70, int(np.max(abs(start-dest))*40)+1)):
        yield start + (dest-start)*t, 'above'

    def cart(p0, p1, h, n, tag):
        nonlocal q
        for t in ramp(n):
            q = ik.solve(q, p0 + (p1-p0)*t, R)
            yield np.concatenate((q, h)), tag

    def digits(h0, h1, n, tag):
        for t in ramp(n):
            yield np.concatenate((q, h0 + (h1-h0)*t)), tag

    yield from cart(above, pickup, opened, 74, 'approach')
    yield from digits(opened, opened, 12, 'align')
    yield from digits(opened, contact, 16, 'close')
    yield from digits(contact, hold, 12, 'squeeze')
    yield from digits(hold, hold, 9, 'hold')
    yield from cart(pickup, above, hold, 62, 'lift')
    yield from cart(above, over, hold, 140, 'carry')
    yield from cart(over, put, hold, 60, 'lower')
    yield from digits(hold, hold, 12, 'pause')
    yield from digits(hold, opened, 18, 'release')
    yield from digits(opened, opened, 7, 'open')
    yield from cart(put, over, opened, 60, 'retract')
