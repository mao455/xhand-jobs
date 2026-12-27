"""Kinematics for C2. Only the empty arm and calibrated planar grasp are needed."""
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

BUNDLE = Path(__file__).resolve().parent / 'bundle'


class Arm:
    """Damped least squares as in the supplied robot.Robot, on the arm alone."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / 'arm.xml'))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body('right_hand_link').id
        self.jac = np.empty((6, 7))
        self.damping = 1e-6 * np.eye(6)
        self.low, self.high = self.m.jnt_range.T
        pads = json.loads((BUNDLE / 'pads.json').read_text())
        self.orientation = np.array(pads['orientation'])
        self.gaps = np.array(pads['gaps'])
        self.rows = np.array(pads['rows'])

    def grip(self, depth):
        # Interpolate in physical pad spacing, in metres.
        row = np.array([np.interp(depth, self.gaps, col) for col in self.rows.T])
        return np.split(row, (3, 15, 27))

    def solve(self, xyz, orientation, seed):
        m, d, i, jac = self.m, self.d, self.palm, self.jac
        d.qpos[:] = seed[:7]
        for _ in range(30):
            mj.mj_kinematics(m, d)
            delta_R = orientation @ d.xmat[i].reshape(3, 3).T
            err = np.r_[xyz - d.xpos[i], Rotation.from_matrix(delta_R).as_rotvec()]
            if err @ err < 1e-16:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], i)
            step = jac.T @ np.linalg.solve(jac @ jac.T + self.damping, err)
            d.qpos[:] = np.clip(d.qpos + step / max(1., abs(step).max() / .25),
                                self.low + .0001, self.high - .0001)
        return d.qpos.copy()
