"""C3. A split thumb grip on two adjacent parts. Only the order and home command are used."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


# Mount convention in the public empty robot model. Pitch about the world X axis.
DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
PALM_ROTATION = Rotation.from_rotvec([-.2, 0, 0]).as_matrix() @ DOWN


class Arm:
    """Seven-axis kinematics in the calibrated base frame, without workcell geometry."""

    def __init__(self):
        path = Path(__file__).resolve().parent / 'bundle' / 'arm.xml'
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body('right_hand_link').id
        self.jac = np.empty((6, 7))
        self.damping = 1e-7 * np.eye(6)

    def ik(self, position, rotation, seed):
        # Keep a continuous solution by starting each solve at the previous target.
        m, d, i, J = self.m, self.d, self.palm, self.jac
        d.qpos[:] = seed
        for _ in range(14):
            mj.mj_kinematics(m, d)
            delta = rotation @ d.xmat[i].reshape(3, 3).T
            e = np.concatenate((position - d.xpos[i], Rotation.from_matrix(delta).as_rotvec()))
            if e @ e < 1e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            d.qpos[:] += J.T @ np.linalg.solve(J @ J.T + self.damping, e)
        return d.qpos.copy()


def grips(width, outer, boost):
    """Pre-shape, both clamped, red clamped, release. Width along Y in mm."""
    # Geometric just-touch configuration at 38 mm, linearized for 36 through 40 mm.
    touch = np.array([1.8, .3, -.019, .07, 1.112, 1.52, 1.12087, 1.52,
                      1.39097, .42, 1.35669, .42])
    touch[[4, 6, 8, 10]] -= (width - 38) * np.array([.0157, .01563, .01172, .01161])
    approach = touch.copy()
    approach[[1, 4, 6, 8, 10]] -= [.078, .093, .093, .073, .073]

    # Bias position servos into contact. The index helps resist red rolling.
    both = touch + np.array([0, .019, .007, 0, 0, 0, .012, .003, .016, .008, 0, 0])
    both += boost * np.array([0, .005, .025, 0, 0, 0, 0, 0, .006, .002, 0, 0])
    both[[4, 10]] += outer

    # Open the thumb tip and ring side. Relieve the proximal thumb only by
    # the torque previously needed to clamp the replaceable part.
    red = both.copy()
    red[1] -= .012 + .005 * boost
    red[2] = -.169
    red[8:] = approach[8:]
    release = both.copy()
    release[[1, 4, 6, 8, 10]] -= [.08, .1, .1, .085, .085]
    return approach, both, red, release


def plan(order, *, seam=1.2, height=105., drop=162., extra=4.5, retx=28., gx=-13.,
         release_z=220., outer=(-.003, -.012), boost=1.):
    """Build palm and hand waypoints. Keyword defaults are the deployment settings."""
    s0, s1, s2 = order['stands']
    length, width, high = np.array(order['drawings'][0][0][1]) * 1000
    approach, both, red, release = grips(width, outer, boost)

    # Work in mm here. seam is the lateral distance from palm origin to
    # the midpoint between parts. The two thumb contact faces lie at Y ~40.
    half_pitch = (length + 3) / 2
    py = 39.94 + width / 2
    z = 1000 * s0[4] + high / 2 + height
    start = np.array([1000 * (s0[0] + s1[0]) / 2 - seam, 1000 * s0[1] - py, z])
    bx, by = np.array(order['bins']['return'][:2]) * 1000
    # Release high enough that blue clears red before hitting the tray.
    # A small positive X bias leaves room for blue to tip towards -X.
    recycle = np.array([bx + retx - half_pitch - seam, by - py + 3, release_z])
    # Leave clearance on the red side and advance 2 mm during closure.
    green = np.array([1000 * s2[0] - half_pitch - seam - extra, 1000 * s2[1] - py - 2, z])
    capture = green + [0, 2, 0]
    x, y = np.array(order['bins']['goal'][:2]) * 1000
    goal = np.array([x - seam + gx, y - py, drop])

    points = []

    def move(name, ticks, position, hand, palm_z=None):
        p = position.copy()
        if palm_z is not None:
            p[2] = palm_z
        points.append((name, ticks, p / 1000, hand))

    move('ready',    47, start,   approach, 270)
    move('lower',    40, start,   approach)
    move('align',     8, start,   approach)
    move('pinch',    20, start,   both)
    move('secure',    6, start,   both)
    move('lift',     30, start,   both, 220)
    move('cross1',   90, recycle, both, 220)
    move('return',   32, recycle, both)
    move('still',     6, recycle, both)
    move('swap',     17, recycle, red)
    move('clear',    36, recycle, red, 245)
    move('seek',     64, green,   red, 245)
    move('reach',    34, green,   red)
    move('settle',    8, green,   red)
    move('grasp',    20, capture, both)
    move('secure2',   6, capture, both)
    move('lift2',    28, capture, both, 220)
    move('cross2',   88, goal,    both, 220)
    move('place',    32, goal,    both)
    move('still2',    6, goal,    both)
    move('open',     17, goal,    release)
    move('withdraw', 54, goal,    release, 290)
    move('done',     90, goal,    release, 290)
    return PALM_ROTATION, points


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.params = {}  # Offline experiments can override plan defaults here.
        self.i = -1
        self.n = 0

    def step(self, o):
        if self.i < 0:
            self.r, self.points = plan(o['order'], **self.params)
            self.j0 = np.array(o['cmd'][:7])
            self.h0 = np.array(o['cmd'][7:])
            self.armq = self.arm.ik(self.points[0][2], self.r, self.j0)
            self.i = 0

        name, ticks, p, h = self.points[self.i]
        # Advance by decisions. A late callback extends the hold without skipping poses.
        self.n += 1
        t = min(1., self.n / ticks)
        t = t * t * (3 - 2 * t)
        if self.i == 0:
            arm = self.j0 + t * (self.armq - self.j0)
            hand = self.h0 + t * (h - self.h0)
        else:
            _, _, prev, fingers = self.points[self.i - 1]
            self.armq = self.arm.ik(prev + t * (p - prev), self.r, self.armq)
            arm = self.armq
            hand = fingers + t * (h - fingers)

        if self.n >= ticks and self.i < len(self.points) - 1:
            self.i += 1
            self.n = 0
        return np.concatenate((arm, hand)), name
