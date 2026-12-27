"""C4 single-transfer pinch. Deployment requires only bundle/arm.xml."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


class Arm:
    """Pose IK on the seven calibrated joints, with no scene geometry."""

    def __init__(self):
        xml = Path(__file__).parent / "bundle" / "arm.xml"
        self.m = mj.MjModel.from_xml_path(str(xml))
        self.d = mj.MjData(self.m)
        self.J = np.empty((6, 7))
        self.b = self.m.body("right_hand_link").id
        self.reg = np.eye(6) * 1e-7

    def ik(self, pos, R, seed):
        # Warm-start from the previous target to keep the redundant arm
        # on a continuous branch. Both errors and the Jacobian are world-frame.
        m, d, J, b = self.m, self.d, self.J, self.b
        q = d.qpos
        q[:] = seed
        for _ in range(24):
            mj.mj_kinematics(m, d)
            dp = pos - d.xpos[b]
            dr = Rotation.from_matrix(R @ d.xmat[b].reshape(3, 3).T).as_rotvec()
            error = np.concatenate((dp, dr))
            if error @ error < 1e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], b)
            step = J.T @ np.linalg.solve(J @ J.T + self.reg, error)
            q += step / max(1., np.abs(step).max() / .26)
        return q.copy()


def ramp(n):
    """Quintic blend with zero endpoint speed and acceleration."""
    for j in range(1, n + 1):
        u = j / n
        yield u*u*u * (10 + u*(6*u - 15))


def grasp(width):
    # Nominal compact stack = 69 mm. During closure the two outer blocks
    # slide toward the middle. Use fingertip travel, in mm, to adjust for
    # stock size. Positive travel always closes the hand.
    extra = (width * 3000 - 69) / 2

    def hand(thumb_mm, fingers_mm):
        # Local pad lever arms (mm/rad). Counter-rotate the thumb base
        # to keep the thumb centered between the middle and ring pads.
        a = (thumb_mm - extra + .3) / 88
        b = (fingers_mm - extra + .7) / 83
        return np.array([
            1.66 - .23*a, .20 + a, .55,     # thumb
            0., .65, .76,                   # index, clear of the stack
            .85 + b, .75,                   # middle
            .816 + b, .75,                  # ring, compensating shorter reach
            .62, .74,                       # little
        ])

    # The single thumb is more compliant than the opposing pair.
    # Preload is commanded as extra travel, with no force sensor.
    preload = 4.0
    return hand(-8., -8.), hand(.65*preload + .35, .25*preload + .25)


def plan(arm, order, home):
    x, y, _, _, top = order["stands"][1]
    gx, gy, _, _, floor, _ = order["bins"]["goal"]
    opened, closed = grasp(order["drawings"][0][0][1][0])

    # Tilt the palm to put the three active pads near the same height.
    # The opposing grip runs along world x. Distances below are in metres.
    down = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
    R = Rotation.from_euler("y", .43).as_matrix() @ down
    ox, oy, z = -.053, .006, .192
    pick = np.array([x + ox, y + oy, z])
    place = np.array([gx + ox, gy + oy, z + floor - top + .007])
    high = np.array([0., 0., .094])
    lifted = pick + np.array([0., 0., .045])
    over_tray = lifted + np.array([gx - x, gy - y, 0.])

    q = arm.ik(pick + high, R, home[:7])
    pre = np.concatenate((q, opened))
    for u in ramp(90):
        yield home + u*(pre - home), "align"
    for u in ramp(52):
        q = arm.ik(pick + (1-u)*high, R, q)
        yield np.concatenate((q, opened)), "approach"
    for _ in range(10):
        yield np.concatenate((q, opened)), "settle"
    for u in ramp(42):
        yield np.concatenate((q, opened + u*(closed - opened))), "gather"
    for _ in range(8):
        yield np.concatenate((q, closed)), "grip"

    # Maintain finger setpoints across both gate boundaries and the descent.
    for phase, n, a, b in [
        ("lift", 42, pick, lifted),
        ("carry", 126, lifted, over_tray),
        ("lower", 60, over_tray, place),
    ]:
        for u in ramp(n):
            q = arm.ik(a + u*(b-a), R, q)
            yield np.concatenate((q, closed)), phase

    for u in ramp(32):
        yield np.concatenate((q, closed + u*(opened - closed))), "release"
    for u in ramp(48):
        q = arm.ik(place + u*high*1.6, R, q)
        yield np.concatenate((q, opened)), "withdraw"
    while True:
        yield np.concatenate((q, opened)), "done"


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.actions = None

    def step(self, o):
        # Advance one setpoint per callback. A late callback stretches
        # the motion without jumping over the slow contact phases.
        if self.actions is None:
            self.actions = plan(self.arm, o["order"], np.array(o["cmd"]))
        return next(self.actions)
