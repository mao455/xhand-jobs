"""C4. One three-pad grasp spanning the entire row. No development state."""
from pathlib import Path

import numpy as np

from robot import Robot, DOWN, rx, rz


# Indexed by the stock width. Each row contains the 12 hand joints at
# contact, opening per mm per side, preload per nominal N and frame data.
GRIP = np.load(Path(__file__).with_name("bundle") / "grip.npy", allow_pickle=False)


def smooth(t):
    """Rest-to-rest interpolation, also zero acceleration at both ends."""
    return t*t*t * (10 + t*(-15 + t*6))


class Policy:
    streams = ()

    # Geometric settings, shared by all orders. The preload is a servo
    # deflection scale. Pad compliance reduces the actual contact force.
    side = -1
    force = 3.0
    gap = 9.0             # opening beyond packed width, mm per side
    lift = 0.055
    drop = 0.011          # clearance budget, including accumulated slip
    run = 144

    def __init__(self):
        self.arm = Robot()    # public empty model, used only for IK
        self.k = 0

    def start(self, order):
        x, y, _, _, z = order["stands"][1]
        gx, gy, _, _, bottom, _ = order["bins"]["goal"]
        width, _, height = order["drawings"][0][0][1]
        touch, spread, press, geom = GRIP[round(width * 1000) - 22]

        # The fitted y axis (thumb to opposing fingertips) becomes world +x.
        turn = rz(self.side * np.pi / 2)
        self.orient = turn @ rx(geom[3]) @ DOWN
        offset = turn @ geom[:3]
        pick = np.array([x, y, z + height/2]) - offset
        place = np.array([gx, gy, bottom + height/2 + self.drop]) - offset
        up = pick + [0, 0, 0.092]
        above = pick + [0, 0, self.lift]
        across = np.r_[place[:2], above[2]]
        away = place + [0, 0, 0.125]

        opened = touch + self.gap * spread
        squeeze = touch + self.force * press
        self.home = self.arm.home()
        self.seed = self.arm.ik(up, self.orient, self.home)
        self.pregrasp = np.r_[self.seed, opened]

        # (calls, phase, final palm position, final hand command).
        # First approach in joint space. Then keep the palm attitude fixed.
        # Pause between axes so servo lag cannot cut across the tray lip.
        self.segments = [
            (72, "approach", up, opened),
            (64, "descend", pick, opened),
            (18, "align", pick, opened),
            (24, "narrow", pick, touch + 3.9 * spread),
            (35, "gather", pick, touch),
            (16, "grasp", pick, squeeze),
            (10, "load", pick, squeeze),
            (56, "lift", above, squeeze),
            (12, "level", above, squeeze),
            (self.run, "carry", across, squeeze),
            (12, "brake", across, squeeze),
            (66, "lower", place, squeeze),
            (12, "settle", place, squeeze),
            # Release both ends together. Let pad pressure decay while the
            # parts still have room to separate before touching the base.
            (2, "release", place, touch + 7.6 * spread),
            (12, "clear", place, opened),
            (68, "retract", away, opened),
            (1, "done", away, opened),
        ]

    def step(self, o):
        # Advance just one sample per decision, even after a late callback.
        if self.k == 0:
            self.start(o["order"])
        self.k += 1
        n = self.k
        for i, (ticks, phase, p, hand) in enumerate(self.segments):
            if n <= ticks or phase == "done":
                u = smooth(min(n / ticks, 1.0))
                if i == 0:
                    return self.home + u * (self.pregrasp - self.home), phase
                _, _, a, b = self.segments[i-1]
                if p is not a:
                    self.seed = self.arm.ik(a + u * (p - a), self.orient, self.seed)
                return np.r_[self.seed, b + u * (hand - b)], phase
            n -= ticks
