"""Empty arm model. Only the public kinematics and joint bounds enter IK."""
from pathlib import Path

import mujoco as mj
import numpy as np
from robot import Robot, PALM


class Arm(Robot):
    def __init__(self):
        path = Path(__file__).resolve().parent / 'bundle' / 'arm.xml'
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        self.idx = self.m.body(PALM).id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, 19))
