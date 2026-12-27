"""C3 巡回补料。轨迹点以毫米计，IK、关节命令采用米和弧度。"""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from chain import HOME, LINKS


# 指列向 +x，掌面向下，再绕世界 x 轴略微倾斜。
DOWN = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
PALM_R = Rotation.from_rotvec([-.17, 0., 0.]).as_matrix() @ DOWN


class Arm:
    """只保留到掌根的 7 个铰链和两个固定变换，逐拍热启动 IK。"""

    def __init__(self):
        xml = '<mujoco><worldbody>'
        for i, (p, q) in enumerate(LINKS):
            xml += f'<body pos="{" ".join(map(str, p))}" quat="{" ".join(map(str, q))}">'
            if i < 7:
                # 占位惯量仅用于编译，部署不对模型做动力学步进。
                xml += '<joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
        xml += '</body>' * len(LINKS) + '</worldbody></mujoco>'
        self.m = mj.MjModel.from_xml_string(xml)
        self.d = mj.MjData(self.m)
        self.J = np.empty((6, 7))
        self.d.qpos[:] = HOME[:7]
        self.reg = 1e-6 * np.eye(6)

    def solve(self, palm_mm):
        m, d, J = self.m, self.d, self.J
        p = palm_mm * .001
        for _ in range(18):
            mj.mj_kinematics(m, d)
            delta = PALM_R @ d.xmat[-1].reshape(3, 3).T
            err = np.concatenate([p - d.xpos[-1], Rotation.from_matrix(delta).as_rotvec()])
            if err @ err < 1e-17:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], len(LINKS))
            dq = J.T @ np.linalg.solve(J @ J.T + self.reg, err)
            d.qpos[:] += dq / max(1., np.max(abs(dq)) / .25)
        return d.qpos.copy()


def fingers(width, depth):
    """拇食对捏红件，无名指背与中指、小指的指腹夹蓝件或绿件。"""
    closed = np.array([
        1.26, .385, 1.31, .064, .83, .81,  # 红件
        .795, .849, 1.82, .001, .659, .975,  # 交换件
    ])
    # 38 mm 深、30 mm 宽为基准。窄件需要补偿两侧指腹的曲率。
    closed[[4, 6, 10]] += (38 - depth) * np.array([.013, .014, .015])
    closed[[6, 10]] += (30 - width) * .007
    opened = closed + [0, -.122, 0, 0, -.105, 0, -.091, 0, .083, 0, -.091, 0]
    return opened, closed


def plan(order, blue, green):
    """产生各段的调用次数、掌根目标、手指目标和阶段名。"""
    width, depth, height = np.array(order['drawings'][0][0][1]) * 1000
    opened, closed = fingers(width, depth)
    # 交换件中心相对掌根的世界坐标偏置。对齐后顶面低于掌根 85.5 mm。
    offset = np.array([16, 85 + depth / 2, -85.5 - height / 2])
    start = blue - offset
    supply = green - offset

    def release_point(name, clearance):
        x, y, _, _, bottom, _ = order['bins'][name]
        center = np.array([x, y, bottom]) * 1000
        center[2] += height / 2 + clearance
        return center - offset

    ret = release_point('return', 17)
    goal = release_point('goal', 15)

    yield 55, start + [0, 0, 65], opened, 'approach'
    yield 28, start + [0, 0, 9], opened, 'descend'
    yield 16, start, opened, 'align'
    yield 8, start, opened, 'settle'
    yield 25, start, closed, 'grasp'
    yield 5, start, closed, 'lock'
    yield 30, start + [0, 0, 38], closed, 'lift'

    # 提离支柱后才侧移红件，退蓝时保持拇指和食指的全部指令。
    spread = np.zeros(12)
    spread[[0, 3]] = [-.079, -.087]
    pair = closed + spread
    single = np.concatenate([pair[:6], opened[6:]])
    yield 24, start + [0, 0, 38], pair, 'separate'
    yield 84, ret + [0, 0, 61], pair, 'carry_rb'
    yield 36, ret, pair, 'lower_blue'
    yield 8, ret, pair, 'pause'
    yield 18, ret, single, 'return_blue'
    yield 35, ret + [0, 0, 74], single, 'clear_return'

    # 离开回收盘后继续侧移，给倾斜的红件与直立的绿件留间隙。
    extra = np.zeros(12)
    extra[[0, 3]] = [-.060, -.067]
    pair = pair + extra
    single = single + extra
    release = opened + spread + extra
    yield 68, supply + [0, 0, 52], single, 'to_supply'
    yield 28, supply + [0, 0, 9], single, 'descend_green'
    yield 16, supply, single, 'align_green'
    yield 8, supply, single, 'settle_green'
    yield 25, supply, pair, 'grasp_green'
    yield 5, supply, pair, 'lock_green'
    yield 30, supply + [0, 0, 38], pair, 'lift_green'
    # 先过交接段。下放时向左移 21 mm，给红件向右倾倒后推动绿件留空间。
    yield 84, goal + [21, 0, 61], pair, 'carry_rg'
    yield 36, goal, pair, 'lower_final'
    yield 8, goal, pair, 'pause_final'
    yield 18, goal, release, 'deliver'
    yield 46, goal + [0, 0, 105], release, 'withdraw'
    yield 48, goal + [0, 0, 105], release, 'rest'


class Policy:
    streams = ('geometry',)

    def __init__(self):
        self.arm = Arm()
        self.traj = None
        self.home = np.array(HOME)
        self.idx = 0
        self.k = 0

    def initialize(self, o):
        order = o['order']
        ps = np.array([a['p'] for a in o['geometry']]) * 1000

        def locate(i):
            # 由料位识别。蓝、绿的定位精度最关键，红件在拇食的开口范围内。
            x, y, _, _, z = order['stands'][i]
            h = order['drawings'][i][0][1][2]
            target = np.array([x, y, z + h / 2]) * 1000
            return ps[np.argmin(np.linalg.norm(ps - target, axis=1))]

        self.traj = list(plan(order, locate(1), locate(2)))
        _, p, hand, _ = self.traj[0]
        self.first = np.concatenate([self.arm.solve(p), hand])

    def step(self, o):
        if self.traj is None:
            if not o.get('geometry'):
                return self.home, 'observe'
            self.initialize(o)
        if self.idx >= len(self.traj):
            return self.last, 'done'

        n, p, hand, phase = self.traj[self.idx]
        # 每次收到决策机会只前进一步，延迟时不会跳过中间指令。
        self.k += 1
        u = self.k / n
        u = u * u * (3 - 2 * u)
        if self.idx == 0:
            q = self.home + u * (self.first - self.home)
        else:
            _, p0, h0, _ = self.traj[self.idx - 1]
            arm = self.arm.solve(p0 + u * (p - p0))
            q = np.concatenate([arm, h0 + u * (hand - h0)])
        if self.k == n:
            self.idx += 1
            self.k = 0
        self.last = q
        return q, phase
