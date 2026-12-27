"""C4. Carry the row in one opposed grasp. Units are m, rad and control ticks."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from pad_data import ARM, PADS, PITCH


# Local grasp frame has the thumb at -y. Rotate the pinch direction onto -x.
DOWN = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
YAW = Rotation.from_rotvec([0., 0., np.pi / 2]).as_matrix()
PALM = YAW @ Rotation.from_rotvec([PITCH, 0., 0.]).as_matrix() @ DOWN
OPENING = np.array([0, .12, 0, 0, 0, 0, .12, 0, .12, 0, 0, 0])


class Arm:
    """Kinematic chain from factory.json and the two fixed URDF mount joints."""

    def __init__(self):
        # Placeholder inertias for the compiler. Only kinematics and Jacobians
        # are used here. This model has no knowledge of the simulated scene.
        xml = '<mujoco><compiler angle="radian" eulerseq="XYZ"/><worldbody>'
        for x, y, z, roll, pitch, yaw in ARM:
            xml += (f'<body pos="{x} {y} {z}" euler="{roll} {pitch} {yaw}">'
                    '<joint axis="0 0 1"/>'
                    '<inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>')
        xml += ('<body pos="-.0375 .0375 0" euler="1.57 0 0">'
                '<body name="palm" pos=".085 .07 .039" '
                'euler="-3.141592653589679 -1.5700000000002663 -3.140796326384804"/>')
        self.m = mj.MjModel.from_xml_string(xml + '</body>' * 8 + '</worldbody></mujoco>')
        self.d = mj.MjData(self.m)
        self.jac = np.empty((6, 7))
        self.palm = self.m.body('palm').id
        self.damping = 1.e-7 * np.eye(6)

    def ik(self, pos, seed):
        """Follow the previous solution with a damped minimum norm update."""
        m, d, i, jac = self.m, self.d, self.palm, self.jac
        q = d.qpos
        q[:] = seed[:7]
        for _ in range(32):
            mj.mj_kinematics(m, d)
            delta = PALM @ d.xmat[i].reshape(3, 3).T
            error = np.concatenate([pos - d.xpos[i], Rotation.from_matrix(delta).as_rotvec()])
            if error @ error < 1.e-19:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], i)
            step = jac.T @ np.linalg.solve(jac @ jac.T + self.damping, error)
            q += step / max(1., np.max(abs(step)) / .24)
        return q.copy()


def pads(width):
    """Interpolate in the width of one block, with hard stops at 22 and 24 mm."""
    mm = np.clip(1000 * width, 22., 24.)
    lo = min(23, int(mm))
    return tuple(np.array(a) + (mm - lo) * (np.array(b) - a)
                 for a, b in zip(PADS[lo], PADS[lo + 1]))


def interpolate(start, end, ticks):
    # Zero velocity and acceleration at both ends.
    for j in range(1, ticks + 1):
        t = j / ticks
        yield start + (end - start) * (t**3 * (10 + t * (-15 + 6 * t)))


def joint_move(start, end, ticks, phase):
    for target in interpolate(start, end, ticks):
        yield target, phase


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.plan = None

    def trajectory(self, order, home):
        x, y, _, _, top = order['stands'][1]
        width, _, height = order['drawings'][0][0][1]
        gx, gy, _, _, floor, _ = order['bins']['goal']
        offset, touch, per_newton = pads(width)
        offset = YAW @ offset
        opened = touch - OPENING
        closed = touch + 4.0 * per_newton  # nominal preload, including pad compliance

        pick = np.array([x, y, top + height / 2])
        approach = pick + [0, 0, .120]
        raised = pick + [0, 0, .046]
        carried = np.array([gx, gy, raised[2]])
        place = np.array([gx, gy, floor + height / 2 + .010])

        seed = self.arm.ik(approach - offset, home)

        def line(start, end, ticks, hand, phase):
            nonlocal seed
            for center in interpolate(start, end, ticks):
                seed = self.arm.ik(center - offset, seed)
                yield np.concatenate([seed, hand]), phase

        yield from joint_move(home, np.r_[seed, opened], 84, 'approach')
        yield from line(approach, pick, 68, opened, 'descend')
        free, loaded = np.r_[seed, opened], np.r_[seed, closed]
        yield from joint_move(free, free, 14, 'settle')
        yield from joint_move(free, loaded, 38, 'close')
        yield from joint_move(loaded, loaded, 10, 'grip')
        yield from line(pick, raised, 45, closed, 'lift')
        yield from line(raised, carried, 120, closed, 'carry')
        yield from line(carried, place, 52, closed, 'lower')
        yield from joint_move(np.r_[seed, closed], np.r_[seed, opened], 24, 'release')
        yield from line(place, place + [0, 0, .135], 65, opened, 'retreat')
        while True:
            yield np.r_[seed, opened], 'done'

    def step(self, o):
        if self.plan is None:
            self.plan = self.trajectory(o['order'], np.array(o['cmd']))
        # Advancing only one sample per callback also limits increments after a delay.
        return next(self.plan)
