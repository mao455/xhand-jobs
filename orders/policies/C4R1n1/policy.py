"""C4 单次三件搬运。部署只依赖工单、初始目标关节角和随附的运动链。"""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


class Arm:
    """仅用七轴臂和固定法兰的标定变换，末端取掌坐标系。"""

    def __init__(self):
        path = Path(__file__).resolve().parent / 'bundle' / 'arm.xml'
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body('right_hand_link').id
        self.jac = np.empty((6, 7))

    def solve(self, position, rotation, seed):
        # 从前一个解开始，阻尼最小二乘迭代，同时约束位置和姿态。
        m, d, i, jac = self.m, self.d, self.palm, self.jac
        q = d.qpos
        q[:] = seed[:7]
        error = np.empty(6)
        for _ in range(40):
            mj.mj_kinematics(m, d)
            error[:3] = position - d.xpos[i]
            diff = rotation @ d.xmat[i].reshape(3, 3).T
            error[3:] = Rotation.from_matrix(diff).as_rotvec()
            if error @ error < 1e-19:
                return q.copy()
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], i)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-7, error)
            q += dq / max(1., np.max(np.abs(dq)) / .24)
        raise ValueError('arm pose outside planning range')


def ease(t):
    """五次插值，两端速度、加速度均为零。"""
    return t * t * t * (10 + t * (-15 + 6 * t))


def fingers(width_mm, opening_mm):
    # 拇指指腹作基准。中指、无名指吸收三块总宽的变化。
    # 86 和 85 为工作点附近的指腹横向位移率，单位 mm/rad。
    thumb = .24 - opening_mm / 86
    middle = 1.022 - (3 * (width_mm - 23) + opening_mm) / 85
    return np.array([
        1.67, thumb, .40,       # 拇指
        0, .82, .37,            # 食指让开
        middle, .35,
        middle - .0326, .35,    # 补偿无名指长度和根部错位
        .82, .37,               # 小指让开
    ])


def plan(order, home, preload=2., height=131., shift=0., travel=108, lift=39., drop=5.):
    """返回逐决策目标，几何调节参数单位为 mm，travel 为横移拍数。"""
    w, _, h = np.array(order['drawings'][0][0][1]) * 1000
    x, y, _, _, base = order['stands'][1]
    gx, gy, _, _, floor, _ = order['bins']['goal']

    # 此掌姿下拇指内缘相对掌心约为 (23.3, -6, -131) mm。
    # 以三块消隙后的包络中心为夹持中心，掌心高度随块高调整。
    rot = Rotation.from_euler('y', .38).as_matrix() @ np.array([
        [0, 0, -1], [1, 0, 0], [0, -1, 0]
    ])
    offset = np.array([-23.3 - 1.5 * w + shift, 6., height + h * .5]) * .001
    src = np.array([x, y, base]) + offset
    dst = np.array([gx, gy, floor + drop * .001]) + offset
    top = src + [0, 0, lift * .001]
    over = np.array([dst[0], dst[1], top[2]])
    init = src + [0, 0, .10]

    opened = fingers(w, 9.)
    held = fingers(w, -preload)  # 位置伺服的预压行程，实际关节由接触约束
    arm = Arm()
    q = arm.solve(init, rot, home)
    start = np.r_[q, opened]
    for i in range(1, 97):
        yield home + (start - home) * ease(i / 96), 'orient'

    p0, f0 = init, opened
    for name, n, p1, f1 in [
        ('lower', 54, src, opened),
        ('align', 10, src, opened),
        ('pinch', 42, src, held),
        ('hold', 12, src, held),
        ('lift', 36, top, held),
        ('cross', travel, over, held),
        ('place', 48, dst, held),
        ('settle', 10, dst, held),
        ('open', 30, dst, opened),
        ('clear', 14, dst, opened),
        ('withdraw', 48, dst + [0, 0, .12], opened),
    ]:
        for i in range(1, n + 1):
            s = ease(i / n)
            if p0 is not p1:
                q = arm.solve(p0 + s * (p1 - p0), rot, q)
            yield np.concatenate((q, f0 + s * (f1 - f0))), name
        p0, f0 = p1, f1
    while True:
        yield np.r_[q, opened], 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.path = None

    def step(self, o):
        # 忙时让动作自然延长，避免按绝对时间追赶而越过合拢或减速段。
        if self.path is None:
            self.path = plan(o['order'], np.array(o['cmd']))
        return next(self.path)
