"""C3. A fixed palm orientation makes two grips independently releasable.

The planner uses mm internally. Convert to metres at the IK boundary.
Each yield advances one command, including when the host skips a callback.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

import robot


class Arm(robot.Robot):
    """Use the public calibrated IK on just the chain up to the palm."""
    def __init__(self):
        path = Path(__file__).resolve().parent / "bundle" / "arm.xml"
        self.m = mj.MjModel.from_xml_path(str(path))
        self.d = mj.MjData(self.m)
        self.idx = self.m.body(robot.PALM).id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, 7))


# Finger angles at first contact for each y dimension, obtained with
# development/design.py. Interpolate for intermediate stock thicknesses.
LENGTHS = (36., 38., 40.)
CONTACT = (
    (.843758, .817540, .790631),  # index
    (.867310, .839364, .811222),  # ring
    (.826165, .798612, .771330),  # little
)
ROTATION = robot.rz(np.pi) @ robot.rx(-.18) @ robot.DOWN
IK_SEED = (.07, .08, -.23, .9, .27, .87, 1.25)


def poses(length):
    index, ring, little = (np.interp(length, LENGTHS, row) for row in CONTACT)
    touch = np.array([1.827, .443879, .82, .165, index, .73,
                      1.856645, .01, ring, .61, little, .61])
    # The middle finger presents its back, so its closing sign is reversed.
    both = touch.copy()
    both[[1, 4, 6, 8, 10]] += [.018, .032, -.032, .009, .009]
    opened = touch.copy()
    opened[[1, 4, 6, 8, 10]] += [-.085, -.076, .059, -.076, -.076]
    red = both.copy()
    red[3:8] = opened[3:8]
    return opened, both, red


def smooth(u):
    return u * u * (3 - 2 * u)


def plan(arm, order):
    sr, sb, sg = np.asarray(order['stands']) * 1000
    br = np.asarray(order['bins']['return']) * 1000
    bg = np.asarray(order['bins']['goal']) * 1000
    _, length, height = np.asarray(order['drawings'][0][0][1]) * 1000
    opened, both, red = poses(length)

    # Palm offsets put the red piece between thumb and ring/little fingers.
    # The other piece lies between index and middle. On resupply keep at
    # least 0.5 mm more separation while centring green under that pinch.
    xr = 23.5
    xb = xr - (sb[0] - sr[0])
    xg = min(-11., xb - .5)
    y = 82 + length / 2
    z = sr[4] + height + 96
    start = np.array([sr[0] + xr, sr[1] + y, z])
    drop = np.array([br[0] + xb + 12, br[1] + y, z - 20])
    supply = np.array([sg[0] + xg, sg[1] + y, z])
    goal = np.array([bg[0] + (xr + xb) / 2, bg[1] + y, z - 21])

    # Reorient high above the stands. All subsequent moves keep the
    # same wrist branch, seeded by the previous Cartesian sample.
    home = arm.home()
    a = start + [0, 0, 85]
    j = arm.ik(a / 1000, ROTATION, IK_SEED)
    approach = np.r_[j, opened] - home
    for k in range(1, 121):
        yield home + smooth(k / 120) * approach, 'approach'

    # Phase, palm destination, hand target, number of 60 Hz commands.
    segments = (
        ('lower', start, opened, 60),
        ('align', start, opened, 15),
        ('grip', start, both, 30),
        ('seat', start, both, 10),
        ('lift', start + [0, 0, 35], both, 28),
        ('gate1', drop + [0, 0, 55], both, 86),
        ('lower_blue', drop, both, 35),
        ('steady', drop, both, 8),
        ('return', drop, red, 20),
        ('clear', drop + [0, 0, 98], red, 46),
        ('transfer', supply + [0, 0, 78], red, 68),
        ('lower_green', supply, red, 52),
        ('align_green', supply, red, 13),
        ('grip_green', supply, both, 26),
        ('seat_green', supply, both, 8),
        ('lift_pair', supply + [0, 0, 35], both, 28),
        ('gate2', goal + [0, 0, 56], both, 86),
        ('lower_pair', goal, both, 38),
        ('steady_pair', goal, both, 8),
        ('deliver', goal, opened, 20),
        ('withdraw', goal + [0, 0, 110], opened, 62),
    )
    hand = opened
    for phase, b, target, ticks in segments:
        for k in range(1, ticks + 1):
            u = smooth(k / ticks)
            j = arm.ik((a + (b - a) * u) / 1000, ROTATION, j)
            yield np.r_[j, hand + (target - hand) * u], phase
        a, hand = b, target
    while True:
        yield np.r_[j, hand], 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.commands = None

    def step(self, o):
        if self.commands is None:
            self.commands = plan(self.arm, o['order'])
        return next(self.commands)
