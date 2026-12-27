"""C1 一次送达。只用开局的工单与已生效关节目标，角度为 rad，长度为 m。"""
import numpy as np

from robot import DOWN, Robot, rx, ry, rz


# 将掌下抓取坐标系的 +y 转向工位 -x，拇指落在两块的 +x 侧。
YAW = rz(np.pi / 2)
ATTITUDE = YAW @ rx(-0.30) @ DOWN

# 以单块宽 30 mm 为基准，中指和无名指指腹在 y = 103.93 mm。
# 夹持时拇指支承面在 y = 42.895 mm，故还要扣去基准多出的 1.032 mm。
REFERENCE = np.array([
    1.686, -0.125, 1.680,       # thumb
    0.0, 0.35, 0.50,          # index
    0.65160, 1.310,           # middle
    0.58496, 1.380,           # ring
    0.35, 0.50,               # little
])
# 每侧张开一米对应的关节增量。拇指两轴配合以减小接触点上下串动。
OPENING = np.array([0, -18, 10, 0, 0, 0, -14, 0, -14.4, 0, 0, 0])
# 按 J^T f / kp 估计静态过行程。两根对指各分担约一半的法向力。
COMPLIANCE = np.array([
    .00048, .00370, .00172, 0, 0, 0, .00210, .00144, .00204, .00144, 0, 0
])


def grasp(width):
    """返回掌到夹持中心的世界系偏移、两块贴合时的指令。"""
    offset = YAW @ np.array([.006, .042895 + width, -.108])
    contact = REFERENCE.copy()
    extra = 2 * (width - .030) - .001032
    contact[6] -= extra / .0716
    contact[8] -= extra / .0692
    return offset, contact


def smooth(t):
    return t * t * (3 - 2 * t)


class Policy:
    streams = ()
    release_height = .004
    tilt = -.18

    def __init__(self):
        self.arm = Robot()
        self.motion = None

    def _sequence(self, order, initial):
        width, _, height = order["drawings"][0][0][1]
        offset, contact = grasp(width)
        pick = np.mean(order["stands"], axis=0)[[0, 1, 4]]
        pick[2] += height / 2
        place = np.array(order["bins"]["goal"], dtype=float)[[0, 1, 4]]
        # 过区后绕夹持中心轻微倾腕，让两块落稳后有间隙。
        # 抬高中心补偿低侧角点下降量，留出指端弹性下沉的余量。
        place[2] += height / 2 + self.release_height + width * abs(np.sin(self.tilt))

        opened = contact + .007 * OPENING
        near = contact + .0026 * OPENING
        # 5 是过行程的设计系数。接触柔度使实际单侧法向力小于 5 N。
        loaded = contact + 5.0 * COMPLIANCE
        position = pick + [0, 0, .090]
        fingers = opened
        joints = self.arm.ik(position - offset, ATTITUDE, initial)
        above = np.concatenate((joints, opened))
        for i in range(1, 76):
            yield initial + smooth(i / 75) * (above - initial), "align"

        # 每项指定阶段、决策次数、末端夹持中心和手指目标。
        # 等高横移覆盖整个交接区，在升降段和过区期间保持同一预紧量。
        high = pick[2] + .067
        stages = [
            ("lower",    65, pick, opened),
            ("settle",   12, pick, opened),
            ("approach", 18, pick, near),
            ("pinch",    30, pick, contact),
            ("load",     18, pick, loaded),
            ("grasp",     9, pick, loaded),
            ("lift",     56, np.array([*pick[:2], high]), loaded),
            ("carry",   155, np.array([*place[:2], high]), loaded),
            ("place",    74, place, loaded),
            ("pause",    10, place, loaded),
            ("unload",   12, place, contact),
            ("open",     28, place, opened),
            ("clear",    60, place + [0, 0, .130], opened),
        ]
        angle = 0.
        for phase, count, end, posture in stages:
            moving = not np.array_equal(end, position)
            end_angle = self.tilt if phase == "place" else angle
            for i in range(1, count + 1):
                u = smooth(i / count)
                if moving:
                    turn = ry(angle + u * (end_angle - angle))
                    palm = position + u * (end - position) - turn @ offset
                    joints = self.arm.ik(palm, turn @ ATTITUDE, joints)
                hand = fingers + u * (posture - fingers)
                yield np.concatenate((joints, hand)), phase
            position, fingers, angle = end, posture, end_angle

        while True:
            yield np.concatenate((joints, fingers)), "done"

    def step(self, o):
        # 每次回调只前进一小步。偶发超拍会延长动作，不会跳过闭合或释放。
        if self.motion is None:
            initial = np.array(o["cmd"], dtype=float, copy=True)
            self.motion = self._sequence(o["order"], initial)
        return next(self.motion)
