"""C3 站内换件。部署输入只有 order、q、cmd，所有状态逐单初始化。"""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


class Arm:
    """七轴空臂的位姿逆解。每个采样点以前一目标为初值，保持同一构型。"""

    def __init__(self):
        chain = Path(__file__).resolve().parent / 'bundle' / 'arm.xml'
        self.model = mj.MjModel.from_xml_path(str(chain))
        self.data = mj.MjData(self.model)
        self.palm = self.model.body('right_hand_link').id
        self.jac = np.empty((6, 7))
        self.damping = 1e-8 * np.eye(6)

    def solve(self, position, rotation, seed):
        m, d, i, jac = self.model, self.data, self.palm, self.jac
        q = d.qpos
        q[:] = seed[:7]
        for _ in range(30):
            mj.mj_kinematics(m, d)
            delta = rotation @ d.xmat[i].reshape(3, 3).T
            err = np.concatenate((position - d.xpos[i], Rotation.from_matrix(delta).as_rotvec()))
            if err @ err < 1e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], i)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping, err)
            q[:] += dq / max(1., np.max(abs(dq)) / .25)
        return q.copy()


def ease(u):
    return u * u * (3 - 2 * u)


class Policy:
    streams = ()

    # 按 [食指/中指, 无名指/小指] 排列，单位 rad。每组前指屈曲、后指抵住后缘。
    deflection = (.004, .006)
    gain = .52
    squeeze_direction = np.array([0., 1., -.6, 0.])

    def __init__(self):
        self.arm = Arm()
        self.program = None

    def step(self, o):
        self.actual = o['q']
        self.target = o['cmd']
        if self.program is None:
            self.program = self.plan(o['order'], np.array(o['cmd']))
        return next(self.program)

    def plan(self, order, home):
        # 以下轨迹坐标用 mm，在求解逆运动学前转换到 m。
        bins = order['bins']
        width, depth, height = np.array(order['drawings'][0][0][1]) * 1000
        stand_r, stand_b, stand_g = np.array(order['stands']) * 1000
        down = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
        self.rotation = Rotation.from_rotvec([-.18, 0., 0.]).as_matrix() @ down

        # 将工件朝 +y 的面固定在掌基点前 142 mm。掌基点比工件顶面高 68 mm。
        def palm_at(xy):
            return np.array([xy[0], xy[1] - (142. - depth * .5), stand_r[4] + height + 68.])

        start = palm_at((stand_r[:2] + stand_b[:2]) * .5 - [5., 0])
        ret = palm_at(np.array(bins['return'][:2]) * 1000 + [-22., 0])
        # 绿件左缘在掌基点右侧至少 15.5 mm，较宽件增加避让量。
        swap = palm_at(stand_g[:2] - [max(15.5, width - 14.5) + width * .5, 0])
        end = palm_at(np.array(bins['goal'][:2]) * 1000 + [-6., 0])

        # 拇指让出工位，食指向中指内收。后指角度随图纸深度调整。
        self.fixed = np.array([.55, .15, .42, .162])
        self.touch = np.array([.13, 1.441, 1.8207, .015, .13, 1.394, 1.6708, .015])
        self.touch[[2, 6]] += (depth - 38) * np.array([.0232, .0238])
        self.opened = self.touch + np.tile([0, -.165, .048, 0], 2)
        self.fingers = self.opened.copy()
        self.active = [False, False]
        self.shift = np.zeros(2)

        self.palm = start + [0, 0, 85]
        self.arm_q = self.arm.solve(self.palm * .001, self.rotation, home)
        aligned = np.concatenate((self.arm_q, self.fixed, self.opened))
        for i in range(64):
            yield home + (aligned - home) * ease((i + 1) / 64), 'align'

        yield from self.move('approach', start, 42)
        yield from self.hold('settle', 6)
        yield from self.close(green=False)
        yield from self.move('lift', start + [0, 0, 34], 23)
        yield from self.move('red_blue', ret + [0, 0, 28], 82)
        yield from self.move('lower_blue', ret + [0, 0, -13], 24)
        yield from self.release(both=False)

        # 仅外侧两指换件，红件夹持环一直闭合。
        # 先竖直抬升，让红件下缘能越过盘中直立的最高蓝件。
        yield from self.move('clear', ret + [0, 0, 50], 31)
        yield from self.move('transfer', swap + [0, 0, 28], 61)
        yield from self.move('approach_green', swap, 21)
        yield from self.hold('settle_green', 6)
        yield from self.close(green=True)
        yield from self.move('lift_green', swap + [0, 0, 31], 22)
        yield from self.move('red_green', end + [0, 0, 25], 80)
        yield from self.move('lower', end + [0, 0, -13], 24)
        yield from self.release(both=True)
        yield from self.move('withdraw', end + [0, 0, 110], 52)
        while True:
            yield self.output('done')

    def output(self, phase):
        for j in range(2):
            if not self.active[j]:
                continue
            # 后指第一关节的实际角减生效目标，用作接触载荷的代理量。
            # 每拍积累小修正，追随微滑。首次起抓给红件额外预紧。
            idx = 13 + 4 * j
            measured = self.actual[idx] - self.target[idx]
            preload = .0012 if phase == 'grip_both' and j == 0 else 0.
            step = self.gain * (self.deflection[j] + preload - measured)
            self.shift[j] = np.clip(self.shift[j] + step, -.02, .17)
            block = slice(4 * j, 4 * j + 4)
            self.fingers[block] = self.touch[block] + self.squeeze_direction * self.shift[j]
        return np.concatenate((self.arm_q, self.fixed, self.fingers)), phase

    def hold(self, phase, count):
        for _ in range(count):
            yield self.output(phase)

    def close(self, green):
        first = 1 if green else 0
        phase = 'grip_green' if green else 'grip_both'
        moving = slice(first * 4, None)
        for i in range(13):
            self.fingers[moving] = self.opened[moving] + (self.touch - self.opened)[moving] * ease((i + 1) / 13)
            yield self.output(phase)
        for j in range(first, 2):
            self.shift[j] = 0.
            self.active[j] = True
        yield from self.hold(phase, 25)

    def release(self, both):
        first = 0 if both else 1
        for j in range(first, 2):
            self.active[j] = False
        old = self.fingers.copy()
        moving = slice(first * 4, None)
        for i in range(12):
            self.fingers[moving] = old[moving] + (self.opened - old)[moving] * ease((i + 1) / 12)
            yield self.output('deliver' if both else 'return')
        yield from self.hold('wait', 7)

    def move(self, phase, dest, count):
        origin = self.palm
        for i in range(count):
            self.palm = origin + (dest - origin) * ease((i + 1) / count)
            self.arm_q = self.arm.solve(self.palm * .001, self.rotation, self.arm_q)
            yield self.output(phase)
