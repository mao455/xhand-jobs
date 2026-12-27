"""C3 单臂巡回补料。部署只用本单图纸、初始目标和空机运动学。"""
import numpy as np

from robot import DOWN, Robot, rx


# 两组指夹各自的开合量，正方向夹紧。单位为弧度。
OPEN = -0.115
TILT = 0.23
# 工件前后尺寸增大时远侧指尖更接近上棱，需增加侧面接触深度。
REACH_PER_MM = 0.0015


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.tick = 0

    def init_path(self, o):
        order = o["order"]
        red, blue, green = np.asarray(order["stands"])
        width, depth, height = order["drawings"][0][0][1]
        self.depth_mm_delta = (depth - 0.038) * 1000
        tilt = rx(-TILT)
        self.R = tilt @ DOWN

        # 从掌坐标原点到指根附近，再到两夹中间的工件上表面。
        reach = REACH_PER_MM * max(0.0, self.depth_mm_delta)
        ref = tilt @ np.array([0, 0.108, -0.0065]) + [0.008, 0.019, -0.043 + reach]
        top = red[4] + height
        ret, goal = (order["bins"][name] for name in ("return", "goal"))
        start = np.r_[(red[:2] + blue[:2]) / 2, top] - ref
        back = np.r_[ret[:2], top] - ref - [0.017, 0.002, 0]
        # 新件越宽，手越向左，给已轻微偏转的红件留出下探间隙。
        supply = np.r_[green[:2], green[4] + height] - ref - [width - 0.010, 0, 0]
        end = np.r_[goal[:2], top] - ref
        up = np.array([0, 0, 0.050])
        above = start + [0, 0, 0.085]
        # 放料时名义底面分别距盘底 13、18 mm，给偏转和微滑留余量。
        low = back - [0, 0, red[4] - ret[4] - 0.013]
        finish = end - [0, 0, red[4] - goal[4] - 0.018]
        clear = finish + [0, 0, 0.110]

        self.q0 = np.array(o["cmd"])
        self.j = self.q0[:7]
        self.above_j = self.robot.ik(above, self.R, self.j)

        # 每行给出段长（决策次数）、阶段、掌位置、红件夹量、换件夹量。
        # 中途小幅递增红件预紧量，补偿接触缓慢滑移导致的卸载。
        self.path = [
            (56, "align", above, OPEN, OPEN),
            (38, "approach", start, OPEN, OPEN),
            (10, "ready", start, OPEN, OPEN),
            (18, "grasp", start, 0.084, 0.078),
            (6, "load", start, 0.084, 0.078),
            (25, "lift", start + up, 0.084, 0.078),
            (98, "gate1", back + up, 0.087, 0.078),
            (32, "lower1", low, 0.087, 0.079),
            (8, "brake", low, 0.087, 0.079),
            (16, "return", low, 0.088, OPEN),
            (6, "clear", low, 0.088, OPEN),
            (32, "raise", back + up, 0.089, OPEN),
            (70, "exchange", supply + up, 0.090, OPEN),
            (24, "reach", supply, 0.091, OPEN),
            (10, "ready2", supply, 0.091, OPEN),
            (18, "replace", supply, 0.092, 0.078),
            (5, "load2", supply, 0.092, 0.078),
            (25, "lift2", supply + up, 0.093, 0.078),
            (96, "gate2", end + up, 0.096, 0.078),
            (32, "lower", finish, 0.097, 0.079),
            (9, "brake2", finish, 0.097, 0.078),
            (15, "goal", finish, OPEN, OPEN),
            (9, "clear2", finish, OPEN, OPEN),
            (36, "withdraw", clear, OPEN, OPEN),
            (40, "settle", clear, OPEN, OPEN),
        ]
        self.k = 0
        self.elapsed = 0

    def fingers(self, red, other):
        # 食指、无名指远节从 +y 侧往回钩，中指、小指近节背面抵住 -y 侧。
        # 两边相向运动，厚度修正系数来自各自接触面附近的角度扫查。
        w = self.depth_mm_delta
        return np.array([
            0.12, 0.10, 0.30,  # 拇指外展
            0.13, 0.36 - TILT, 1.68 - 0.36 - 0.015 * w + red,
            1.97 - TILT + 0.012 * w - red, 0.70,
            0.36 - TILT, 1.605 - 0.36 - 0.016 * w + other,
            1.825 - TILT + 0.0115 * w - other, 0.70,
        ])

    def step(self, o):
        if self.tick == 0:
            self.init_path(o)
        if self.k >= len(self.path):
            return self.cmd.copy(), "done"

        # 按实际调用推进。偶发超拍会延长该段，不会跳过开合指令。
        self.tick += 1
        n, phase, p, a, b = self.path[self.k]
        u = (self.tick - self.elapsed) / n
        u = u * u * (3 - 2 * u)
        if self.k == 0:
            self.j = self.q0[:7] * (1 - u) + self.above_j * u
            hand = self.q0[7:] * (1 - u) + self.fingers(a, b) * u
        else:
            _, _, p0, a0, b0 = self.path[self.k - 1]
            self.j = self.robot.ik(p0 + u * (p - p0), self.R, self.j)
            hand = self.fingers(a0 + (a - a0) * u, b0 + (b - b0) * u)
        self.cmd = np.r_[self.j, hand]
        if self.tick >= self.elapsed + n:
            self.elapsed += n
            self.k += 1
        return self.cmd.copy(), phase
