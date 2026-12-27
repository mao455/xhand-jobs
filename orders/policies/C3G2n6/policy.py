"""C3. Two independent scissor pinches, with the index/middle pair always on red."""
import json
from pathlib import Path

import numpy as np

from robot import Robot


# Each row stores the palm orientation, the vector from palm to the midpoint
# of the two top faces (mm, world axes), and two 12-DoF hand configurations.
_GRIPS = json.loads((Path(__file__).resolve().parent / "bundle" / "hand.json").read_text())
# Additional flexion targets in radians, from first contact to full load.
# Proximal/distal pairs for index, middle, ring and little finger in that order.
_PRELOAD = 9 * np.array([-.0024, 0, .0025, .0027, -.0024, 0, .0025, .0018])


def grip_for(width):
    """Use calibrated stock widths, interpolating joint angles between rows."""
    width = round(float(width), 6)  # Remove round-off from conversion to mm.
    center = _GRIPS["38"]
    edge = _GRIPS["36" if width < 38 else "40"]
    fraction = min(abs(width - 38) / 2, 1.)

    def blend(field):
        return (1 - fraction) * np.array(center[field]) + fraction * np.array(edge[field])

    return np.array(center["R"]), np.array(center["off"]), blend("q"), blend("pre")


def smooth(t):
    """Rest-to-rest quintic, with zero endpoint accelerations."""
    return t*t*t*(10 + t*(-15 + t*6))


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.path = None

    def step(self, o):
        if self.path is None:
            self.path = self.plan(o["order"], np.array(o["cmd"]))
        return next(self.path)

    def plan(self, order, start):
        # Geometry in mm up to the IK boundary. Stock is common to the three stands.
        _, width, height = np.array(order["drawings"][0][0][1]) * 1000
        rotation, offset, contact, opened = grip_for(width)
        held = contact.copy()
        held[4:] += _PRELOAD
        # Hand indices 0:8 include the parked thumb and the red pinch.
        red_only = np.r_[held[:8], opened[8:]]
        green_contact = np.r_[held[:8], contact[8:]]

        stands = np.array(order["stands"]) * 1000
        recycle, goal = (np.array(order["bins"][k]) * 1000 for k in ("return", "goal"))
        pick = np.r_[stands[:2, :2].mean(axis=0), stands[0, 4] + height]
        # The ring/little finger contact line is about 21 mm right of the reference.
        # Offset the return slightly to keep the red part clear of the left wall.
        drop1 = np.r_[recycle[:2] + [-18, 0], height + 32]
        swap = np.r_[stands[2, :2] + [-21, 0], stands[2, 4] + height]
        drop2 = np.r_[goal[:2], height + 32]
        high = np.array([0, 0, 73])

        pos = pick + high
        arm = self.robot.ik((pos - offset) / 1000, rotation, start[:7])
        hand = opened
        first = np.r_[arm, hand]
        for k in range(1, 76):
            yield start + (first - start) * smooth(k/75), "approach"

        def move(phase, count, p=None, fingers=None, linear=False):
            """Advance once per callback. A delayed command cannot skip a waypoint."""
            nonlocal pos, arm, hand
            if fingers is None:
                fingers = hand
            for k in range(1, count + 1):
                t = k/count if linear else smooth(k/count)
                if p is not None:
                    target = (pos + t*(p - pos) - offset) / 1000
                    arm = self.robot.ik(target, rotation, arm)
                yield np.r_[arm, hand + (fingers - hand)*t], phase
            if p is not None:
                pos = p
            hand = fingers

        yield from move("align", 35, pick)
        yield from move("settle", 9)
        yield from move("pinch", 18, fingers=contact, linear=True)
        yield from move("load", 7, fingers=held, linear=True)
        yield from move("hold", 6)
        yield from move("lift", 26, pick + high)
        yield from move("gate1", 47, drop1 + high)

        yield from move("lower_blue", 28, drop1)
        yield from move("damp", 7)
        yield from move("return", 10, fingers=red_only)
        yield from move("clear", 25, drop1 + high)
        yield from move("supply", 42, swap + high)
        yield from move("align_green", 28, swap)
        yield from move("settle", 8)
        yield from move("pinch_green", 18, fingers=green_contact, linear=True)
        yield from move("load_green", 7, fingers=held, linear=True)
        yield from move("hold", 6)

        yield from move("lift_pair", 26, swap + high)
        yield from move("gate2", 45, drop2 + high)
        yield from move("lower_pair", 28, drop2)
        yield from move("damp", 7)
        yield from move("deliver", 12, fingers=opened)
        yield from move("retract", 37, drop2 + high*1.55)
        while True:
            yield np.r_[arm, hand], "done"
