"""C4 controller for the simulated xArm7 and right XHand. Units are m and rad."""
from typing import NamedTuple

import numpy as np

from robot import DOWN, Robot, rx, rz


def grasp(width, preload):
    """Return two 12-joint commands, for free entry and for sustained compression.

    'width' excludes the two air gaps. The middle and ring pads define a fixed
    plane. Adjust the thumb for stock width while keeping its tip at pad height.
    The local derivative of thumb reach is about 55 mm/rad near this posture.
    """
    u = (.069 - width) / .055
    touch = np.array([
        1.65, .164 + u, 1.615 - .87 * u,  # thumb
        0., .30, .30,                     # index clear of the parts
        .30, 1.28,                        # middle
        .32, 1.145,                       # ring
        .30, .30,                         # little finger clear
    ])
    # Open about 8 mm each side, allowing for stand pitch and placement error.
    loose = touch + np.array([
        0., -.14, .115, 0., 0., 0., -.065, -.135, -.065, -.135, 0., 0.,
    ])
    # Approximate J_normal.T / position gain. Split the opposing load between
    # two fingers. Preload scales the command. Contact and servo compliance
    # reduce the actual normal force.
    bias = np.array([
        .009 / 17, .058 / 17, .004 / 9, 0., 0., 0.,
        .031 / 17, .015 / 9, .0318 / 17, .015 / 9, 0., 0.,
    ])
    return loose, touch + preload * bias


class Target(NamedTuple):
    phase: str
    ticks: int
    palm: np.ndarray
    fingers: np.ndarray


class Policy:
    """Use calibrated kinematics and passive compliance. Advance once per reply."""

    streams = ()
    # Parameters in the grasp frame, with distances in metres.
    yaw_sign = 1
    preload = 4.
    depth = .021           # measured down from stock top
    transport_z = .126     # nominal underside during transport
    floor_gap = .007       # nominal underside clearance on release

    def __init__(self):
        self.robot = Robot()
        self.tick = 0
        self.segment = 0

    def _plan(self, order, initial):
        x, y, _, _, deck = order['stands'][1]
        gx, gy, _, _, floor, _ = order['bins']['goal']
        sizes = [drawing[0][1] for drawing in order['drawings']]
        width = sum(size[0] for size in sizes)
        height = sizes[1][2]
        loose, grip = grasp(width, self.preload)

        # Yaw maps the opposition axis onto world -x. In the pitched hand,
        # middle and ring contacts are at lateral offsets -4 and +16 mm.
        # Their common plane is 126.65 mm forward of the palm origin.
        yaw = rz(self.yaw_sign * np.pi / 2)
        self.rotation = yaw @ rx(-.32) @ DOWN
        offset = yaw @ np.array([.006, .12665 - width / 2, -.1025])
        pick = np.array([x, y, deck + height - self.depth]) - offset
        above = pick + [0., 0., .114]
        lifted = pick + [0., 0., self.transport_z - deck]
        over_goal = lifted + [gx - x, gy - y, 0.]
        release = over_goal + [0., 0., floor + self.floor_gap - self.transport_z]
        clear = release + [0., 0., .130]

        self.arm = self.robot.ik(above, self.rotation, initial)
        self.start = np.array(initial, dtype=float)
        self.aligned = np.r_[self.arm, loose]
        self.plan = (
            Target('align',    90, above,     loose),
            Target('approach', 64, pick,      loose),
            Target('rest',     10, pick,      loose),
            Target('close',    36, pick,      grip),
            Target('hold',     10, pick,      grip),
            Target('lift',     44, lifted,    grip),
            Target('transfer', 102, over_goal, grip),
            Target('lower',    62, release,   grip),
            Target('settle',    9, release,   grip),
            Target('release',  24, release,   loose),
            Target('clear',    60, clear,     loose),
        )

    def step(self, o):
        if self.segment == 0 and self.tick == 0:
            self._plan(o['order'], o['q'])
        if self.segment == len(self.plan):
            return np.r_[self.arm, self.plan[-1].fingers], 'done'

        target = self.plan[self.segment]
        self.tick += 1
        t = self.tick / target.ticks
        f = t * t * (3 - 2 * t)  # zero endpoint slopes
        if self.segment == 0:
            command = self.start * (1 - f) + self.aligned * f
        else:
            prev = self.plan[self.segment - 1]
            if not np.array_equal(prev.palm, target.palm):
                # Keep a continuous IK branch along each straight Cartesian leg.
                p = prev.palm * (1 - f) + target.palm * f
                self.arm = self.robot.ik(p, self.rotation, self.arm)
            fingers = prev.fingers * (1 - f) + target.fingers * f
            command = np.r_[self.arm, fingers]
        if self.tick == target.ticks:
            self.segment += 1
            self.tick = 0
        return command, target.phase
