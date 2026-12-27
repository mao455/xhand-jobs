"""C3 单手换料。工单和观测使用米，以下掌轨迹与尺寸计算使用毫米。"""
from dataclasses import dataclass

import numpy as np
from robot import DOWN, Robot, rx


@dataclass
class Move:
    """各段终点。掌坐标和手指的闭合量分别插值。"""
    frames: int
    phase: str
    palm: np.ndarray
    red: float
    other: float
    support: bool = True
    palm_delay: int = 0


def smooth(u):
    return u * u * (3 - 2 * u)


class Policy:
    streams = ('geometry',)
    # 闭合量是指令参数，并非传感器读数。中、无名指近节每单位约 0.0048 rad。
    HOLD = 4.2
    INDEX_TARGET = 0.88
    R = rx(-0.14) @ DOWN

    def __init__(self):
        self.robot = Robot()
        self.home = self.robot.home()
        self.plan = []
        self.segment = self.tick = 0
        self.trim = 0.
        self.last_tag = 'observe'
        self.rest = 0
        self.previous = None

    def _parts(self, geometry):
        # 同规格件在初态的料柱一一对应，之后只按局内 id 跟踪。
        return [a for a in geometry if len(a['boxes']) == 1 and
                np.max(abs(np.asarray(a['boxes'][0]['half']) * 2 - self.size)) < 1e-4]

    def _start(self, order, geometry):
        self.size = np.asarray(order['drawings'][0][0][1])
        parts = self._parts(geometry)
        if len(parts) != 3:
            return False
        positions = np.array([a['p'] for a in parts])
        stands = np.asarray(order['stands'])
        best = np.linalg.norm(positions[None, :, :2] - stands[:, None, :2], axis=2).argmin(axis=1)
        if len(set(best)) != 3:
            return False
        self.ids = [parts[j]['id'] for j in best]
        self.bins = np.array([order['bins'][name] for name in ('goal', 'return', 'goal')])
        red, blue, green = positions[best] * 1000
        width, depth, _ = self.size * 1000
        # 由两个远节指垫 y 向支撑点在标称厚度 38 mm 处线性化。
        self.middle = .897 + (38 - depth) * .0207
        # 拇指落在缝中。offset 是掌原点到两件中点的世界系向量。
        offset = np.array([6.5, 72.1 + depth / 2, -103.0])
        start = (red + blue) / 2 - offset
        half_pitch = (width + 3) / 2
        ret = np.r_[self.bins[1, :2] * 1000, 70.] - offset - [half_pitch, 0, 0]
        away = ret - [23, 0, 0]
        # 给红件的轻微偏转留出横向余量。先竖直降到绿件旁，再斜移靠拢。
        take = green - offset - [half_pitch + 3.45, 0, 0]
        approach = take - [2.5, 3, 0]
        goal = np.r_[self.bins[0, :2] * 1000, 45.] - offset

        hold = self.HOLD
        self.plan = [
            Move(50, 'align', start + [0, 0, 85], -6, -6, False),
            Move(32, 'approach', start, -6, -6, False),
            Move(8, 'settle', start, -6, -6, False),
            Move(18, 'grip', start, hold, hold, False),
            Move(6, 'grip', start, hold, hold, False),
            Move(28, 'lift', start + [0, 0, 53], hold, hold),
            Move(60, 'carry', ret + [0, 0, 53], hold, hold),
            Move(26, 'lower', ret, hold, hold),
            Move(16, 'exchange', away, hold, -16, palm_delay=4),
            Move(10, 'release', away, hold, -16),
            Move(26, 'raise', away + [0, 0, 82], hold, -16),
            Move(50, 'transfer', approach + [0, 0, 82], hold, -16),
            Move(29, 'acquire', approach, hold, -16),
            Move(12, 'touch', take, hold, -16),
            Move(16, 'regrip', take, hold, hold),
            Move(6, 'regrip', take, hold, hold),
            Move(26, 'lift2', take + [0, 0, 53], hold, hold),
            Move(60, 'carry2', goal + [0, 0, 78], hold, hold),
            Move(30, 'lower2', goal, hold, hold),
            Move(15, 'place', goal, -14, -14, False),
            Move(40, 'retract', goal + [0, 0, 100], -14, -14, False),
        ]
        self.arm = self.robot.ik(self.plan[0].palm * .001, self.R, self.home)
        self.first = np.r_[self.arm, self._hand(-6, -6)]
        return True

    def _hand(self, red, other):
        # 拇指为两个夹钳共用。无名指张开后，不再扣减拇指对红件的预紧。
        thumb = .10 + .00355 * (red + max(0., other))
        m = self.middle
        ring = m - .063
        index_load = red - self.HOLD + 1.4 + self.trim
        little_load = other - self.HOLD
        return np.array([
            1.68, thumb, 1.62, .072,
            m - .010 + .0048 * index_load, 1.94 - m + .0035 * index_load,
            m + .0048 * red, 1.93 - m + .0035 * red,
            ring + .0048 * other, 1.93 - ring + .0035 * other,
            ring - .065 + .0048 * little_load, 1.995 - ring + .0035 * little_load,
        ])

    def _move(self, o):
        end = self.plan[self.segment]
        self.tick += 1
        u = smooth(self.tick / end.frames)
        if self.segment == 0:
            target = self.home * (1 - u) + self.first * u
        else:
            start = self.plan[self.segment - 1]
            # 食指压住红件外缘，抵抗绕拇指和中指夹持线的翻滚。
            # 位置伺服误差作为负载代理，限制单拍变化和累积修正。
            if end.support or (start.support and self.tick == 1):
                proxy = (o['cmd'][11] - o['q'][11]) / .0049
                delta = np.clip(.62 * (self.INDEX_TARGET - proxy), -.32, .38)
                self.trim = np.clip(self.trim + delta, -8., 15.)
            fingers = self._hand(start.red * (1 - u) + end.red * u,
                                 start.other * (1 - u) + end.other * u)
            delay = end.palm_delay
            v = smooth(max(0, self.tick - delay) / (end.frames - delay))
            point = start.palm * (1 - v) + end.palm * v
            self.arm = self.robot.ik(point * .001, self.R, self.arm)
            target = np.r_[self.arm, fingers]
        if self.tick == end.frames:
            self.segment += 1
            self.tick = 0
        return target, end.phase

    def _finish(self, o):
        # 末段用几何帧复核投影与静置，接触、稳定和工单验收仍由平台独立判定。
        parts = {a['id']: a for a in o['geometry'] or ()}
        if all(k in parts for k in self.ids):
            p = np.array([parts[k]['p'] for k in self.ids])
            R = np.array([parts[k]['R'] for k in self.ids]).reshape(3, 3, 3)
            half = abs(R) @ (self.size / 2)
            inside = np.all(abs(p[:, :2] - self.bins[:, :2]) + half[:, :2]
                            <= self.bins[:, 2:4] / 2 + .001)
            if self.previous is not None and inside and np.max(abs(p - self.previous)) < .00015:
                self.rest += 1
            else:
                self.rest = 0
            self.previous = p
        self.tick += 1
        # 先撤至安全高度，留出额外静置时间。超出复核窗口也保持收手。
        if self.rest >= 8 or self.tick >= 90 or self.last_tag == 'done':
            return o['cmd'], 'done'
        return o['cmd'], 'inspect'

    def step(self, o):
        # 每收到一次决策机会只推进一拍，调度延迟不会引起轨迹跳跃。
        if not self.plan:
            if not o['geometry'] or not self._start(o['order'], o['geometry']):
                return np.asarray(o['cmd']), 'observe'
        if self.segment < len(self.plan):
            target, self.last_tag = self._move(o)
        else:
            target, self.last_tag = self._finish(o)
        return np.asarray(target, dtype=float), self.last_tag
