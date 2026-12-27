"""C2 双样块抽检。在同一个拇指上保留两个可独立松开的夹点。"""

import numpy as np

from geometry import planes
from robot import Robot


def smooth(t):
    """五次插值，端点速度、加速度为零。"""
    t = min(max(t, 0.), 1.)
    return t**3 * (10. + t * (6. * t - 15.))


class Policy:
    streams = ()

    # 米。位置指令以两个标称样块中心的中点为参考，离手后仍沿用这个坐标系。
    cruise_z = .112
    grip_above_center = .013
    test_gap = .037
    release_gap = .016
    sidestep = .057
    preload = 8.  # planes 返回的单位法向预载关节增量的倍数

    def __init__(self):
        self.robot = Robot()
        self.seq = []
        self.count = 0
        self.state = 'start'

    def add(self, phase, ticks, pos=None, hand=None):
        self.seq.append((phase, ticks, pos, hand))

    def pick_plan(self, order):
        width, depth, height = order['drawings'][0][0][1]
        stands = np.array(order['stands'])
        self.colors = order['colors']
        self.bins = order['bins']
        self.h = height
        self.lane = (width + .003) / 2
        x, y = stands[:, :2].mean(0)
        pick = np.array([x, y, stands[0, 4] + height / 2])

        # 中指和无名指中心相对掌心约为 -4 和 +16 mm。
        # 让拇指指腹的最高点与两样块间的缝隙对齐。
        self.R, self.off, pre, touch, dq = planes(self.robot, depth, center_x=.006)
        self.off[2] -= self.grip_above_center
        self.pre = touch + .55 * (pre - touch)
        self.closed = touch + self.preload * dq

        self.add('shape', 51, pick + [0, 0, .092], self.pre)
        self.add('lower', 44, pick)
        self.add('align', 13)
        self.add('pinch', 26, hand=self.closed)
        self.add('seat', 10)
        self.add('lift', 33, [x, y, self.cruise_z])
        self.add('scan', 66, [x, order['scan'][1], self.cruise_z])

    def place_plan(self, color):
        # 工单中第一个色标对应小 x 柱。手指下标相对于 12 维手部向量。
        j = self.colors.index(color)
        side = 2*j - 1
        opened = self.closed.copy()
        opened[6+2*j:8+2*j] -= [.19, .04]

        x, y, _, _, floor, _ = self.bins['test']
        test = np.array([x - side*(self.lane + .001), y, floor + self.h/2 + self.test_gap])
        away = test - [side*self.sidestep, 0, 0]
        self.add('to_test', 81, [*test[:2], self.cruise_z])
        self.add('lower_test', 36, test)
        self.add('ready_test', 10)
        self.add('open_' + color, 17, away, opened)
        # 先避开落点上方的空间，另一对夹点一直保持原来的关节目标。
        self.add('settle_test', 53, [*away[:2], self.cruise_z])
        self.add('clear_test', 39, [*test[:2], self.cruise_z])

        x, y, _, _, floor, _ = self.bins['release']
        second = np.array([x + side*self.lane, y, floor + self.h/2 + self.release_gap])
        self.add('to_release', 81, [*second[:2], self.cruise_z])
        self.add('lower_release', 38, second)
        self.add('ready_release', 12)
        self.add('unpinch', 19, hand=self.pre)
        self.add('settle_release', 24)
        self.add('clear_release', 48, [*second[:2], .166])

    def step(self, o):
        if self.state == 'start':
            self.pick_plan(o['order'])
            cmd = np.array(o['cmd'])
            self.home = cmd[:7]
            self.hand = cmd[7:]
            self.q = self.home
            self.pos = self.robot.fk(self.home)[0] + self.off
            self.state = 'pick'

        if not self.seq and self.state == 'pick':
            if not o['events']['registered']:
                return np.concatenate((self.q, self.hand)), 'read'
            self.place_plan(o['events']['inspect'])
            self.state = 'place'
        if not self.seq:
            return np.concatenate((self.q, self.hand)), 'done'

        # 每次回调推进一个目标，超拍时不跳过松指等关键动作。
        phase, n, pos, hand = self.seq[0]
        self.count += 1
        u = v = smooth(self.count / n)
        if phase.startswith('open_'):
            # 先松一指，延后一拍开始侧移。手臂侧移用 16 拍，手指打开用 13 拍。
            u = smooth((self.count - 1) / (n - 1))
            v = smooth(self.count / 13)
        pt = self.pos if pos is None else self.pos + u * (pos - self.pos)
        fingers = self.hand if hand is None else self.hand + v * (hand - self.hand)
        if phase == 'shape':
            if self.count == 1:
                self.first = self.robot.ik(pos - self.off, self.R, self.home)
            self.q = self.home + u * (self.first - self.home)
        elif pos is not None:
            self.q = self.robot.ik(pt - self.off, self.R, self.q)

        if self.count == n:
            self.count = 0
            self.pos, self.hand = pt, fingers
            self.seq.pop(0)
        return np.concatenate((self.q, fingers)), phase
