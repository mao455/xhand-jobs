"""Task-space paths and the three-finger top grasp for a square 24 mm handle."""
import numpy as np
from scipy.interpolate import CubicSpline

from robot import DOWN, rx, rz


class Grip:
    # Millimetres are converted to metres here. In tool coordinates +x is
    # along the handle, +y is on the middle and ring finger side.
    PITCH = -.40
    PALM_TO_PINCH = np.array([6., 60.55765, -132.4664]) * .001
    TOUCH = np.array([
        1.62, .36, .94,             # thumb
        0., .22, .25,                # index, kept away
        1.31853, .08147,             # middle
        1.26863, .13137,             # ring
        .22, .25,                    # little, kept away
    ])
    # Differential flexion spreads the pads while preserving their pitch.
    OPEN_PER_M = np.array([0, -1/.066, 0, 0, 0, 0, -1/.055, 1/.055, -1/.055, 1/.055, 0, 0])
    # Static servo deflection estimate, calibrated by offline lift tests.
    PRELOAD = np.array([.0003, .0036, .001, 0, 0, 0, .00252, .00169, .00252, .00169, 0, 0])

    def __init__(self, theta, retry=False):
        U = rz(theta)
        self.R = U @ rx(self.PITCH) @ DOWN
        reach = .026 if retry else .023
        self.delta = U @ (np.array([reach, 0, .0055]) - self.PALM_TO_PINCH)
        self.loose = self.TOUCH + .0023 * self.OPEN_PER_M
        self.tight = self.TOUCH + 6. * self.PRELOAD

    def goal(self, tool):
        return tool + self.delta


def smooth(x):
    return (x*x*(3 - 2*x))[:, None]


def joint_path(a, b, n):
    return a + (b - a) * smooth(np.arange(1, n+1)/n)


def arm_path(robot, seed, start, end, rotation, frames):
    """Follow one continuous IK branch with zero endpoint speeds."""
    knots = np.linspace(0, frames, 1 + max(3, frames//5))
    angles = []
    for xyz in start + (end - start) * smooth(knots/frames):
        seed = robot.ik(xyz, rotation, seed)
        angles.append(seed)
    spline = CubicSpline(knots, angles, bc_type='clamped')
    return spline(np.arange(1, frames+1))


def transfer(robot, cmd, pose, target, retry):
    """Precompute one pick and place while the arm is stationary."""
    p, theta = pose
    grip = Grip(theta, retry)
    start = np.array([p[0], p[1], .130])
    above = np.array([target[0], target[1], start[2]])
    # Some pitch develops under gravity. Release a little above the floor.
    finish = np.array([target[0], target[1], target[4] + .025])
    seed = cmd[:7].copy()
    seed[6] = -2. - theta
    initial = np.r_[robot.ik(grip.goal(start), grip.R, seed), grip.loose]
    approach_frames = max(58, int(np.max(abs(cmd - initial)) * 36) + 1)
    plan = []

    def add(path, stage):
        plan.extend((u, stage) for u in path)

    def hand(joints, count, stage):
        a = plan[-1][0]
        add(joint_path(a, np.r_[a[:7], joints], count), stage)

    def move(a, b, count, stage):
        last = plan[-1][0]
        arm = arm_path(robot, last[:7], grip.goal(a), grip.goal(b), grip.R, count)
        add(np.column_stack((arm, np.tile(last[7:], (count, 1)))), stage)

    add(joint_path(cmd, initial, approach_frames), 'approach')
    hand(grip.loose, 12, 'align')
    move(start, p, 68, 'lower')
    hand(grip.loose, 12, 'settle')
    hand(grip.tight, 24, 'grasp')
    hand(grip.tight, 10, 'hold')
    move(p, start, 58, 'lift')
    hand(grip.tight, 6, 'check')
    move(start, above, 94, 'carry')
    move(above, finish, 52, 'land')
    hand(grip.tight, 10, 'place')
    hand(grip.loose, 16, 'release')
    move(finish, above, 48, 'withdraw')
    hand(grip.loose, 18, 'clear')
    return plan
