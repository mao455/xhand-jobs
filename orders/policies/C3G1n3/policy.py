"""C3 共享拇指夹持。部署只读取 order、cmd 和当前关节位置 q。"""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


# 掌的固定姿态使中指、无名指并排对着拇指。规划尺寸用 mm，IK 用 m。
DOWN = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
GRIP = Rotation.from_rotvec([-.12, 0, 0]).as_matrix() @ DOWN


class Arm:
    """只包含七轴臂及安装变换的空机运动学链。"""

    def __init__(self):
        path = Path(__file__).parent / 'bundle' / 'arm.xml'
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body('right_hand_link').id
        self.jac = np.empty((6, 7))

    def ik(self, position, orientation, seed):
        m, d, i, J = self.m, self.d, self.palm, self.jac
        d.qpos[:] = seed[:7]
        for _ in range(16):
            mj.mj_kinematics(m, d)
            difference = orientation @ d.xmat[i].reshape(3, 3).T
            e = np.concatenate([position - d.xpos[i],
                                Rotation.from_matrix(difference).as_rotvec()])
            if e @ e < 1e-17:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-7 * np.eye(6), e)
            d.qpos[:] += dq / max(1., np.max(abs(dq)) / .2)
        return d.qpos.copy()


def grasps(width):
    """给出张开、夹两件、只夹红件三种指令。"""
    # 在 38 mm 垫块附近线性化指尖的 y 坐标。两节等量反向转动保持末节方向。
    dw = width - 38.
    touch = np.array([
        1.67, .10, 1.62,                           # 拇指
        .074, .970 - dw/50, .820 + dw/50,          # 食指
        .982366 - dw/50, .807634 + dw/50,          # 中指
        .92157 - dw/48, .86843 + dw/48,            # 无名指
        .55, .54,                                  # 小指避让
    ])
    opened = touch.copy()
    opened[1] -= .105
    opened[[4, 6, 8]] -= .13
    opened[[5, 7, 9]] += .13

    # 法向力经近似雅可比转置和伺服刚度换算成关节预紧角。
    # 6 是预紧设计值，真实接触力还取决于指腹、工件姿态及接触柔度。
    preload = 6.
    thumb = np.array([.00020, .003306, .00028]) * preload
    middle = np.array([.00467, .003295]) * preload
    both = touch.copy()
    both[:3] += 2 * thumb
    both[4:6] += middle / preload
    both[6:8] += middle
    both[8:10] += np.array([.00458, .003295]) * preload
    single = both.copy()
    single[:3] -= thumb
    single[8:10] = opened[8:10]
    return opened, both, single


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.stage = 0
        self.tick = 0
        self.plan = []
        self.R = GRIP

    def setup(self, o):
        order = o['order']
        length, width, height = np.asarray(order['drawings'][0][0][1]) * 1000
        a, b, green = np.asarray(order['stands']) * 1000
        ret = np.asarray(order['bins']['return']) * 1000
        goal = np.asarray(order['bins']['goal']) * 1000
        opened, both, single = grasps(width)

        # 以下点以双件名义中心为基准。拇指顶点偏在掌原点的 +x 侧。
        self.delta = np.array([6., 74. + width/2, -96.])
        start = (a[:2] + b[:2]) / 2
        half_pitch = (length + 3.) / 2
        exchange = ret[:2] - [half_pitch, 0.]
        pickup = green[:2] - [half_pitch + 3.25, 1.5]
        approach = pickup - [3.25, 0.]
        end = goal[:2]
        z = a[4] + height/2
        green_z = green[4] + height/2 + 3.
        blue_z = ret[4] + height/2 + 14.
        goal_z = goal[4] + height/2 + 14.

        def add(ticks, phase, xy, z_mm, hand):
            self.plan.append((ticks, phase, np.r_[xy, z_mm] - self.delta, hand))

        add(75, 'approach', start, z + 85, opened)
        add(47, 'down', start, z, opened)
        add(10, 'settle', start, z, opened)
        add(22, 'close', start, z, both)
        add(8, 'hold', start, z, both)
        add(30, 'lift', start, z + 55, both)
        add(73, 'transfer', exchange, z + 55, both)
        add(34, 'deposit', exchange, blue_z, both)
        add(10, 'still', exchange, blue_z, both)

        # 只撤无名指，食指跟随红件。先留侧隙竖直下降，再水平进给。
        add(19, 'release', exchange, blue_z, single)
        add(32, 'clear', exchange, z + 75, single)
        add(68, 'move', approach, z + 75, single)
        add(46, 'descend', approach, green_z, single)
        add(18, 'prepare', pickup, green_z, single)
        add(18, 'regrip', pickup, green_z, both)
        add(8, 'hold_pair', pickup, green_z, both)
        add(30, 'take', pickup, z + 60, both)
        add(78, 'deliver', end, z + 60, both)
        add(47, 'lower', end, goal_z, both)
        add(10, 'wait', end, goal_z, both)
        add(20, 'open', end, goal_z, opened)
        add(42, 'retreat', end, z + 90, opened)
        add(90, 'done', end, z + 90, opened)

        self.q = np.array(o['cmd'], dtype=float)
        self.home = self.q.copy()
        self.first = self.arm.ik(self.plan[0][2] / 1000, self.R, self.q)
        self.follow = False

    def step(self, o):
        if not self.plan:
            self.setup(o)
        n, phase, p, h = self.plan[self.stage]
        self.tick += 1
        u = min(1., self.tick / n)
        w = u * u * (3 - 2*u)
        if self.stage == 0:
            self.q = self.home + (np.concatenate([self.first, h]) - self.home) * w
        else:
            _, _, p0, h0 = self.plan[self.stage - 1]
            self.q[:7] = self.arm.ik((p0 + (p - p0) * w) / 1000, self.R, self.q)
            self.q[7:] = h0 + (h - h0) * w

        if phase == 'release':
            self.follow = True
        elif phase == 'open':
            self.follow = False
            self.q[11] = self.index_hold + (h[4] - self.index_hold) * w
        if self.follow:
            # 始终让食指近节指令略超前于实测角，随红件缓慢转动补足第三接触点。
            self.index_hold = min(1.32, max(h[4], o['q'][11] + .00467 * .8))
            self.q[11] = self.index_hold

        # 按完成的决策数推进，偶发延迟时不会跨过抓放动作。
        if self.tick >= n and self.stage + 1 < len(self.plan):
            self.stage += 1
            self.tick = 0
        return self.q.copy(), phase
