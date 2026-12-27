"""B 工单。部署只订阅按颜色分好的点云，逐次生成一拍绝对关节目标。"""
import numpy as np

from locate import locate
from motion import Pick
from robot import Robot


class Policy:
    streams = ("clouds",)
    sequence = ("red", "blue")

    def __init__(self):
        self.robot = Robot()
        self.poses = None
        self.index = 0
        self.plan = None

    def step(self, o):
        cmd = np.asarray(o["cmd"], dtype=float).copy()
        if self.index == len(self.sequence):
            return cmd, "done"

        order = o["order"]
        bins = order["bins"]
        if self.poses is None:
            # 两件一起定位。红件取放路径不经过蓝件，避免后续手臂遮挡。
            poses = {}
            for color in self.sequence:
                drawing = order["drawings"][order["colors"].index(color)]
                pose = locate(o["clouds"][color], drawing, bins["source"])
                if pose is None:
                    return cmd, "observe"
                poses[color] = pose
            self.poses = poses

        color = self.sequence[self.index]
        if self.plan is None:
            if color == "blue" and not o["events"]["first"]:
                return cmd, "confirm_red"
            center, angle = self.poses[color]
            # 沿 +y 的柄从另一侧对捏，避免腕部接近运动学奇异位形。
            reverse = angle > np.pi / 4
            yaw = angle - np.pi if reverse else angle
            pick = Pick(self.robot, cmd, center, yaw, bins[color], reverse)
            self.plan = pick.run()

        try:
            q, phase = next(self.plan)
            return q, color + "_" + phase
        except StopIteration:
            self.plan = None
            self.index += 1
            return cmd, color + "_clear"
