"""C2 paired inspection. Only order and the one-shot scan event are needed."""
from collections import deque
from typing import NamedTuple

import numpy as np

from geometry import planes
from robot import Robot, rx, ry


class Move(NamedTuple):
    name: str
    frames: int
    center: np.ndarray              # midpoint of the opposing contact planes
    fingers: np.ndarray             # twelve absolute joint targets
    lean: tuple = (0., 0.)          # rotations about world y and local x


def ease(u):
    return u * u * (3. - 2. * u)


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.moves = deque()
        self.frame = 0
        self.order = None
        self.inspection = None

    def _pickup(self, order):
        self.order = order
        r = self.robot
        home = r.home()
        self.arm = home[:7].copy()
        self.hand = home[7:].copy()
        _, depth, height = order['drawings'][0][0][1]
        x, y, _, _, top = np.mean(order['stands'], axis=0)

        # Middle and ring fingers oppose the two samples separately. The
        # thumb bridges their seam. Shift the hand 0.25 mm toward the middle
        # finger relative to the nominal 6 mm offset to balance both grips.
        self.down, self.offset, self.opened, touch, compliance = planes(
            r, depth, center_x=.00625, pitch=-.12, thumb0=1.67, distal=1.67,
            spacing=.010)
        self.grip = touch + 6. * compliance
        self.center = r.fk(self.arm)[0] + self.offset
        self.lean = (0., 0.)
        above = np.array([x, y, self.center[2]])
        # Pinch above the center of mass to limit roll during one-sided carry.
        pick = np.array([x, y, top + .5 * height + .009])
        high = pick + [0., 0., .055]
        scan = np.array([x, order['scan'][1], high[2]])
        self.pick_z = pick[2]
        self.aim_arm = r.ik(above - self.offset, self.down, self.arm)
        self.moves.extend([
            Move('aim', 51, above, self.opened),
            Move('lower', 81, pick, self.opened),
            Move('align', 33, pick, touch),
            Move('grip', 21, pick, self.grip),
            Move('lift', 69, high, self.grip),
            Move('read', 153, scan, self.grip),
        ])

    def _delivery(self, color):
        self.inspection = color
        j = self.order['colors'].index(color)
        side = 2 * j - 1
        test = self.order['bins']['test']
        release = self.order['bins']['release']
        pitch = self.order['stands'][1][0] - self.order['stands'][0][0]
        high = self.center[2]

        # Tilt toward the requested side and compensate for the first sample
        # rocking back toward the other one on landing.
        lean = (side * .38, -.135)
        above = np.array([test[0] + side * .006, test[1], high])
        drop = np.array([above[0], above[1], test[4] + .088])
        aside = drop + [-side * .035, 0., .020]
        keep = self.grip.copy()
        finger = 6 + 2 * j
        keep[finger:finger+2] = self.opened[finger:finger+2]
        keep[8 - 2 * j] += .005  # compensate for thumb unloading

        second = np.array([release[0] + side * pitch / 2, release[1], high])
        low = np.array([second[0], second[1], self.pick_z - .015])
        self.moves.extend([
            Move('to_test', 198, above, self.grip, lean),
            Move('test_lower', 51, drop, self.grip, lean),
            Move('hover', 9, drop, self.grip, lean),
            Move('inspect', 16, aside, keep, lean),
            Move('settle', 60, aside, keep, lean),
            # With only one finger opposing the thumb, the heavier blocks
            # gradually roll in the grip. Limit this transfer to 3.3 seconds.
            Move('clear', 54, above, keep),
            Move('to_release', 102, second, keep),
            Move('release_lower', 42, low, keep),
            Move('unload', 23, low, self.opened),
            Move('retract', 75, second + [0., 0., .045], self.opened),
        ])

    def step(self, o):
        if self.order is None:
            self._pickup(o['order'])
        if not self.moves:
            if self.inspection is not None:
                return np.concatenate((self.arm, self.hand)), 'done'
            receipt = o['events']
            if not receipt['registered']:
                return np.concatenate((self.arm, self.hand)), 'scan'
            self._delivery(receipt['inspect'])

        m = self.moves[0]
        self.frame += 1
        w = ease(self.frame / m.frames)
        hand_w = w
        if m.name == 'inspect':
            # Begin opening first. Pull the held block sideways and up once the
            # clamping force starts to fall, well before the other block lands.
            hand_w = ease(min(1., self.frame / 12))
            w = ease(max(0., (self.frame - 2) / 14))

        fingers = self.hand + hand_w * (m.fingers - self.hand)
        if m.name == 'aim':
            arm = self.arm + w * (self.aim_arm - self.arm)
        else:
            p = self.center + w * (m.center - self.center)
            a, b = (u + w * (v - u) for u, v in zip(self.lean, m.lean))
            turn = ry(a) @ rx(b)
            # Rotate about the grasp, keeping the palm offset in the same frame.
            arm = self.robot.ik(p - turn @ self.offset, turn @ self.down, self.arm)
            self.arm = arm
        if self.frame == m.frames:
            self.moves.popleft()
            self.center, self.lean, self.hand = m.center, m.lean, m.fingers
            self.arm = arm
            self.frame = 0
        return np.concatenate((arm, fingers)), m.name
