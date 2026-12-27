"""C3 巡回补料与换件。仅使用 order，按回调逐点推进，每次输出绝对关节目标。"""

import numpy as np

from robot import DOWN, Robot, rx


# 本模块笛卡尔路点用 mm。仅在调用逆解时转成 m。
UP = np.array([0., 0., 1.])
PALM_ROTATION = rx(-0.12) @ DOWN
CARRY_HEIGHT = 58.0       # 相对料柱上物件中心
FINGER_SUM = 1.76         # 长指两屈曲关节的基准和，rad


def finger_targets(depth, thumb, fixed, exchangeable, follow=0.0):
    """用前后尺寸和等效预紧量求 12 个手指目标。

    中指、食指夹红件，无名指夹蓝件或绿件，拇指末节横跨两件。
    三个预紧参数均是换算到关节位置的标称值，负值用来张开。
    follow 使食指指腹向内跟进，保持末节朝向。
    """
    # 两指的安装点不同。近端每转 1 rad，夹持间距局部约变 53 mm。
    mid = 1.0 + (38 - depth) / 53
    ring = 0.945 + (38 - depth) / 53
    q = np.array([
        1.67, 0.10 + 0.0034 * thumb, 1.62 + 0.0003 * thumb,
        0.041, mid + 0.005 * fixed, FINGER_SUM - mid + 0.003 * fixed,
        mid + 0.005 * fixed, FINGER_SUM - mid + 0.003 * fixed,
        ring + 0.005 * exchangeable, FINGER_SUM - ring + 0.003 * exchangeable,
        0.55, 0.55,
    ])
    q[4] += follow
    q[5] -= follow
    return q


class Path:
    def __init__(self, robot):
        self.robot = robot
        self.q = robot.home()
        self.palm = None

    def move(self, name, ticks, palm=None, hand=None):
        """首段在高处插值关节，此后固定掌姿沿直线走。停顿也保持伺服目标。"""
        q0 = self.q.copy()
        if hand is None:
            hand = q0[7:]
        if palm is None:
            palm = self.palm
        if self.palm is None:
            approach = self.robot.ik(palm * 0.001, PALM_ROTATION, q0)
        for i in range(1, ticks + 1):
            t = i / ticks
            a = t * t * (3 - 2 * t)
            if self.palm is None:
                arm = q0[:7] + (approach - q0[:7]) * a
            elif palm is self.palm:
                arm = q0[:7]
            else:
                target = self.palm + (palm - self.palm) * a
                arm = self.robot.ik(target * 0.001, PALM_ROTATION, self.q)
            self.q = np.concatenate((arm, q0[7:] + (hand - q0[7:]) * a))
            yield self.q, name
        self.palm = palm

    def separate(self, red):
        # 保持红件悬空，待无名指开始张开再移向左边，避免蓝件落地回弹碰到红件。
        q0 = self.q.copy()
        for i in range(1, 16):
            t = i / 15
            a = t * t * (3 - 2 * t)
            u = min(max((i - 2) / 11, 0.), 1.)
            target = self.palm - np.array([11.0 * u * u * (3 - 2 * u), 0., 0.])
            arm = self.robot.ik(target * 0.001, PALM_ROTATION, self.q)
            self.q = np.concatenate((arm, q0[7:] + (red - q0[7:]) * a))
            yield self.q, 'exchange'
        self.palm = target

    def execute(self, order):
        width, depth, height = np.array(order['drawings'][0][0][1]) * 1000
        x, y = np.mean(order['stands'][:2], axis=0)[:2] * 1000
        xg, yg = np.array(order['stands'][2][:2]) * 1000
        z0 = order['stands'][0][4] * 1000
        ret = np.array(order['bins']['return'][:2]) * 1000
        goal = np.array(order['bins']['goal'][:2]) * 1000
        half_pitch = (width + 3) / 2
        # 拇指最前端对准相邻件的缝，指腹接近半高。
        offset = np.array([6., 74 + depth / 2, -98.])
        start = np.array([x, y, z0 + height / 2]) - offset
        top = start + UP * CARRY_HEIGHT
        opened = finger_targets(depth, -35, -18, -18)
        both = finger_targets(depth, 10, 5, 5)
        red = finger_targets(depth, 5, 5, -23, follow=0.045)
        replaced = finger_targets(depth, 10, 5, 5, follow=0.042)

        yield from self.move('align', 50, start + UP * 82, opened)
        yield from self.move('approach', 46, start)
        yield from self.move('settle', 10)
        yield from self.move('pinch', 22, hand=both)
        yield from self.move('grip', 10)
        yield from self.move('lift', 40, top)

        # 蓝件在右，对准回收盘中心偏右 6 mm，为松指后的侧移留空间。
        hover = top + np.r_[ret - [x + half_pitch - 6, y], 0]
        yield from self.move('carry1', 96, hover)
        yield from self.move('lower', 42, hover - UP * 77)
        yield from self.move('relax', 8)
        yield from self.separate(red)
        yield from self.move('clear', 32, hover)

        # 避开红件偏转后的下角。先垂直下降，再在恒定高度向绿件靠拢。
        green = start + np.array([xg - x - half_pitch - 4.8, yg - y - 2.8, 0])
        yield from self.move('seek', 94, green + UP * CARRY_HEIGHT)
        yield from self.move('approach2', 42, green)
        yield from self.move('settle2', 9)
        green = green + np.array([2.8, 1.0, 0])
        yield from self.move('slide', 15, green)
        yield from self.move('pinch2', 22, hand=replaced)
        yield from self.move('grip2', 10)
        yield from self.move('lift2', 40, green + UP * CARRY_HEIGHT)

        end = top + np.r_[goal - [x, y], 0]
        yield from self.move('carry2', 94, end)
        yield from self.move('lower2', 44, end - UP * 81)
        yield from self.move('settle3', 8)
        yield from self.move('release', 18, hand=opened)
        yield from self.move('withdraw', 45, end + UP * 50)
        while True:
            yield self.q, 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.path = Path(Robot())
        self.actions = None

    def step(self, o):
        # 回调晚到时仍沿用上一目标，恢复后走下一个点，不追赶绝对时钟。
        if self.actions is None:
            self.actions = self.path.execute(o['order'])
        return next(self.actions)
