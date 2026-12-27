"""C1. A single three-pad pinch on the outside faces of the pair."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


# In the untilted grasp, palm +x points along world +y and the fingers
# extend along world +x. Pitch brings the two shorter pads level with thumb.
PALM_ROT = Rotation.from_rotvec([0., .41, 0.]).as_matrix() @ np.array(
    [[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
PALM_TO_PAIR = np.array([.06444, .01525, -.141])  # world axes, m


class Arm:
    """Seven-axis IK using the public calibration, following robot.Robot.ik."""

    def __init__(self):
        path = Path(__file__).resolve().parent / 'bundle' / 'arm.xml'
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        self.palm = self.data.body('right_hand_link')
        self.jac = np.empty((6, 7))
        self.damping = np.eye(6) * 1e-6

    def solve(self, point):
        # Keep the redundant axis continuous by starting at the previous target.
        m, d, j = self.model, self.data, self.jac
        lo, hi = m.jnt_range.T
        for _ in range(60):
            mj.mj_kinematics(m, d)
            delta = PALM_ROT @ self.palm.xmat.reshape(3, 3).T
            error = np.concatenate((point - self.palm.xpos,
                                    Rotation.from_matrix(delta).as_rotvec()))
            if error @ error < 1e-16:
                return d.qpos.copy()
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, j[:3], j[3:], self.palm.id)
            step = j.T @ np.linalg.solve(j @ j.T + self.damping, error)
            d.qpos[:] = np.clip(d.qpos + step / max(1., abs(step).max() / .25),
                                lo + .0001, hi - .0001)
        raise ValueError('C1 palm waypoint outside calibrated workspace')


def fingers(half_span_mm, preload_mm):
    """Linearized pad positions in the pitched grasp, lengths in mm."""
    # Reference outer-face gap 95.87 - 33.01. Joint sensitivities
    # approximately 85, -84 and -84 mm/rad. Index base trails middle by
    # about 0.46 mm in world x. Last two fingers stay out of the squeeze.
    travel = 31.43 - half_span_mm + preload_mm
    bend = travel / 84.
    return np.array([1.45, .50 + travel / 85., .18,
                     0., .8945 + bend, .45, .90 + bend, .45,
                     .73, .40, .73, .40])


def blend(ticks):
    """Quintic interpolation with zero end velocity and acceleration."""
    for n in range(1, ticks + 1):
        u = n / ticks
        yield u**3 * (10. - 15.*u + 6.*u*u)


class Policy:
    streams = ()
    preload_mm = .85
    release_gap = .0035

    def __init__(self):
        self.arm = Arm()
        self.motion = None

    def _plan(self, order, home):
        sizes = np.array([part[0][1] for part in order['drawings']])
        half_span_mm = 500. * sizes[:, 0].sum()
        half_height = .5 * sizes[0, 2]
        sx, sy, _, _, sz = np.mean(order['stands'], axis=0)
        gx, gy, _, _, gz, _ = order['bins']['goal']
        pick = np.array([sx, sy, sz + half_height]) - PALM_TO_PAIR
        place = np.array([gx, gy, gz + half_height + self.release_gap]) - PALM_TO_PAIR
        hover = pick + [0., 0., .085]
        lift = pick + [0., 0., .045]
        over_bin = lift + [gx - sx, gy - sy, 0.]
        clear = place + [0., 0., .117]
        opened = fingers(half_span_mm, -10.)
        held = fingers(half_span_mm, self.preload_mm)

        self.arm.data.qpos[:] = home[:7]
        target = np.concatenate((self.arm.solve(hover), opened))
        for f in blend(102):
            yield home + f * (target - home), 'align'

        # Only one of translation and grip changes in each segment.
        pos, hand = hover, opened
        for name, ticks, end, shape in (
            ('lower', 50, pick, opened),
            ('settle', 10, pick, opened),
            ('pinch', 33, pick, held),
            ('grip', 8, pick, held),
            ('lift', 36, lift, held),
            ('carry', 108, over_bin, held),
            ('land', 58, place, held),
            ('pause', 8, place, held),
            ('release', 24, place, opened),
            ('withdraw', 60, clear, opened),
        ):
            for f in blend(ticks):
                if end is not pos:
                    joints = self.arm.solve(pos + f * (end - pos))
                else:
                    joints = self.arm.data.qpos
                target = np.concatenate((joints, hand + f * (shape - hand)))
                yield target, name
            pos, hand = end, shape
        while True:
            yield target.copy(), 'done'

    def step(self, o):
        # Advance by one target per callback. A late callback extends the
        # previous hold instead of skipping a piece of the grasp trajectory.
        if self.motion is None:
            self.motion = self._plan(o['order'], np.array(o['cmd'], dtype=float))
        return next(self.motion)
