"""C3 双件夹持与换件。内部几何用毫米，IK 输入用米，关节用弧度。"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot import DOWN, Robot, rx


# 零手指关节角、掌姿 DOWN 下的轴和远端表面，原点在掌坐标系原点。
# 仅由公开设备模型生成，不含工单、夹持结果或物料位姿。
with np.load(Path(__file__).parent / "bundle" / "skin.npz") as f:
    PIVOT, AXIS = f["x"], f["a"]
    SKIN = tuple(f[f"p{i}"] for i in range(5))

CHAINS = ((2, 1, 0), (5, 4, 3), (7, 6), (9, 8), (11, 10))
PITCH = -0.19
TILT = rx(PITCH)
PALM_ROTATION = TILT @ DOWN
FLEXION = 1.94 + PITCH


def pad_points(finger, q):
    """从远端向近端逐轴旋转，返回相对掌原点的世界轴向坐标。"""
    points = SKIN[finger]
    for joint in CHAINS[finger]:
        rot = Rotation.from_rotvec(AXIS[joint] * q[joint]).as_matrix()
        points = (points - PIVOT[joint]) @ rot.T + PIVOT[joint]
    return points @ TILT.T


def fit_finger(q, finger, y):
    """保持末节倾角，解指腹最靠近拇指的点在 y 平面上的关节角。"""
    j = 2 * finger + 2
    for _ in range(6):
        q[j + 1] = FLEXION - q[j]
        points = pad_points(finger, q)
        contact = points[points[:, 1].argmin()]
        residual = contact[1] - y
        if abs(residual) < 1e-5:
            break
        # 近节长 55.8 mm，工作点附近的有效力臂约 54 mm。
        q[j] += np.clip(residual / 54, -0.2, 0.2)
    return contact


def grasp(width):
    # 拇指前端跨在两件接缝处。中指和无名指分别夹两个工件。
    q = np.array([1.64, 0.13, 1.42, 0.08, 0.48, 0.75, 1., 0.7, 1., 0.7, 0.48, 0.75])
    thumb = pad_points(0, q)
    t = thumb[thumb[:, 1].argmax()]
    y = t[1] + width
    m, r = (fit_finger(q, finger, y) for finger in (2, 3))
    z = -(m[2] + r[2] + 2 * t[2]) / 4 + 1
    # 中指和无名指的 x 分别约为 -4、16 mm。
    offset = np.array([-6, -y + width / 2, z])

    approach = q.copy()
    approach[1] -= 5 / 55
    for finger in (2, 3):
        fit_finger(approach, finger, y + 5)

    # 依据伺服刚度和力臂估计的预紧角，实际接触载荷由物理引擎决定。
    preload = 6 * np.array([0, .0034, -.0001, 0, 0, 0, .005, .0036, .005, .0036, 0, 0])
    pair = q + preload
    pair[1] += preload[1]
    red = q + preload
    fit_finger(red, 3, y + 9)
    # 外侧两指限制绕夹持轴的转动。换件只打开蓝件侧的两指。
    for finger, extra in ((1, 2.6), (4, 2.1)):
        fit_finger(approach, finger, y + 5)
        fit_finger(pair, finger, y - extra)
        fit_finger(red, finger, y - extra if finger == 1 else y + 9)
    free = approach.copy()
    free[[1, 4, 6, 8, 10]] -= 6 / 75
    return offset, approach, pair, red, free


def ease(i, count):
    t = i / count
    return t * t * (3 - 2 * t)


class Route:
    """先在安全初态规划，后续每次回调只发下一帧，超拍不跳过动作。"""

    def __init__(self, robot):
        self.robot = robot
        self.frames = []

    def approach(self, position, fingers):
        home = self.robot.home()
        self.arm = self.robot.ik(position / 1000, PALM_ROTATION, home[:7])
        self.position, self.fingers = position, fingers
        target = np.r_[self.arm, fingers]
        for i in range(1, 47):
            self.frames.append((home + (target - home) * ease(i, 46), "approach"))

    def move(self, count, phase, position=None, fingers=None):
        if fingers is None:
            fingers = self.fingers
        for i in range(1, count + 1):
            s = ease(i, count)
            if position is not None:
                p = self.position + (position - self.position) * s
                self.arm = self.robot.ik(p / 1000, PALM_ROTATION, self.arm)
            hand = self.fingers + (fingers - self.fingers) * s
            self.frames.append((np.r_[self.arm, hand], phase))
        if position is not None:
            self.position = position
        self.fingers = fingers

    def plan(self, order):
        _, width, height = np.multiply(order["drawings"][0][0][1], 1000)
        a, b, g = np.multiply(order["stands"], 1000)
        back, goal = (np.multiply(order["bins"][key], 1000) for key in ("return", "goal"))
        offset, opened, pair, red, free = grasp(width)
        half_pitch = (b[0] - a[0]) / 2

        start = np.r_[(a[:2] + b[:2]) / 2, a[4] + height / 2] + offset
        drop = np.r_[back[:2] - [half_pitch, 0], back[4] + 32 + height / 2] + offset
        # 为红件下端的倾斜留出 5 mm。无名指合拢时将绿件带到拇指旁。
        refill = np.r_[g[:2] - [half_pitch, 0], g[4] + height / 2] + offset + [-5, -2.3, 0]
        finish = np.r_[goal[:2], goal[4] + 17 + height / 2] + offset

        self.approach(start + [0, 0, 91], opened)
        self.move(32, "descend", start)
        self.move(8, "settle")
        self.move(18, "pinch", fingers=pair)
        self.move(8, "hold")
        lift = len(self.frames)
        self.move(24, "lift", start + [0, 0, 56])
        self.move(50, "carry1", drop + [0, 0, 56])
        self.move(22, "lower1", drop)
        self.move(7, "pause1")
        unload = len(self.frames)
        self.move(10, "exchange", fingers=red)
        self.move(9, "single")
        self.move(21, "raise", drop + [0, 0, 65])
        # 先额外向外避让 2.5 mm，红件下端越过绿件顶面后再水平靠近。
        self.move(39, "seek", refill + [-2.5, 0, 65])
        self.move(24, "descend2", refill + [-2.5, 0, 0])
        self.move(7, "pause2", refill)
        reload_at = len(self.frames)
        self.move(15, "grasp2", fingers=pair)
        self.move(8, "hold2")
        self.move(24, "lift2", refill + [0, 0, 50])
        self.move(51, "carry2", finish + [0, 0, 50])
        self.move(26, "lower2", finish)
        self.move(7, "pause3")
        self.move(14, "release", fingers=free)
        self.move(12, "free")
        self.move(40, "retreat", finish + [0, 0, 120])

        # 接触点偏离重心，红件有偏转趋势。缓慢跟进食指维持三点夹持。
        # 无名指在换件后需要补偿第二次夹取的横向偏置。
        for i, (cmd, _) in enumerate(self.frames):
            u = np.clip((i - lift) / (reload_at + 2 - lift), 0, 1)
            v = np.clip((i - unload + 4) / 24, 0, 1)
            cmd[11] += 4 * u / 85
            cmd[15] += 1.6 * v / 85
        return self.frames


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.frames = None
        self.index = 0

    def step(self, o):
        if self.frames is None:
            self.frames = Route(self.robot).plan(o["order"])
        if self.index >= len(self.frames):
            return self.frames[-1][0], "done"
        self.index += 1
        return self.frames[self.index - 1]
