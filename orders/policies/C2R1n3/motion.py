"""Position IK for the calibrated arm. The XML contains only the chain to the palm."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def smooth(t):
    """Cubic time law, zero endpoint speeds."""
    return (3 - 2*t) * t * t


class IK:
    def __init__(self):
        path = Path(__file__).with_name("bundle") / "kin.xml"
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        self.palm = self.model.body("right_hand_link").id
        self.jac = np.empty((6, 7))
        self.damping = 1e-7 * np.eye(6)

    def solve(self, position, orientation, seed):
        """Warm start from the last target to stay on one elbow branch."""
        m, d, jac, i = self.model, self.data, self.jac, self.palm
        q = d.qpos
        q[:] = seed[:7]
        for _ in range(22):
            mj.mj_kinematics(m, d)
            delta = orientation @ d.xmat[i].reshape(3, 3).T
            error = np.concatenate((position - d.xpos[i], Rotation.from_matrix(delta).as_rotvec()))
            if error @ error < 1e-17:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], i)
            q += jac.T @ np.linalg.solve(jac @ jac.T + self.damping, error)
        return q.copy()
