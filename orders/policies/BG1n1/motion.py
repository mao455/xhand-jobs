"""One scoop transfer. Units are metres and radians except where marked."""
import numpy as np
from robot import DOWN, rx, rz

# Offline pad geometry and joint spring calculations in calc.py.
# Thumb, index, middle, ring, pinky in the supplied joint order. The pinky
# stays clear of the wider head on the reversed approach.
TOUCH = np.array([
    1.52, .3, .86, 0., 1.405234, .09, 1.410709, .09, 1.378028, .09, .17, .2])
OPEN = np.array([
    1.517002, .263501, .846646, 0., 1.368335, .076882, 1.37372, .076869,
    1.341554, .076942, .17, .2])
CLOSE = np.array([
    1.522438, .329672, .880507, 0., 1.415141, .096653, 1.420595, .096629,
    1.388035, .096767, .17, .2])


def smooth(t):
    return t * t * (3 - 2 * t)


class Pick:
    def __init__(self, robot, cmd, src, yaw, dest, reverse=False,
                 force=6., opening=2., up=.001, xoff=None):
        self.robot = robot
        self.cmd = cmd.copy()
        self.src = np.array(src)
        self.dest = np.r_[dest[:2], dest[4] + .022]
        # opening is the additional gap per side in mm. force is the nominal
        # thumb preload in N, balanced by three fingers on the opposite face.
        self.open = TOUCH + (OPEN - TOUCH) * (opening / 3.5)
        self.closed = TOUCH + (CLOSE - TOUCH) * (force / 6)
        self.orientation = rz(yaw) @ rx(-.4) @ DOWN
        if xoff is None:
            xoff = -.023 if reverse else .032
        self.offset = rz(yaw) @ np.array([xoff, -.052424, .136176 + up])

    def ik(self, center, hand):
        arm = self.robot.ik(center + self.offset, self.orientation, self.cmd)
        self.cmd = np.r_[arm, hand]
        return self.cmd

    def run(self):
        # Approach in joint space while high. All other legs keep the palm
        # orientation fixed, with the previous IK solution as the next seed.
        above_src = np.r_[self.src[:2], .135]
        above_dest = np.r_[self.dest[:2], .135]
        initial = self.cmd.copy()
        ready = self.ik(above_src, self.open)
        n = max(86, int(60 * np.max(abs(initial[:7] - ready[:7])) * .95))
        for j in range(n):
            yield initial + (ready - initial) * smooth((j + 1) / n), "approach"

        # Each count is in decisions. A slow callback stretches the movement
        # instead of jumping over intermediate joint targets.
        start = above_src
        for stage, end, hand, n in (
            ("lower", self.src, self.open, 58),
            ("align", self.src, self.open, 15),
            ("grip", self.src, self.closed, 18),
            ("load", self.src, self.closed, 10),
            ("lift", above_src, self.closed, 46),
            ("move", above_dest, self.closed, 97),
            ("place", self.dest, self.closed, 48),
            ("steady", self.dest, self.closed, 10),
            ("free", self.dest, self.open, 14),
            ("letgo", self.dest, self.open, 12),
            ("retract", above_dest, self.open, 45),
        ):
            hand_start = self.cmd[7:].copy()
            for j in range(n):
                f = smooth((j + 1) / n)
                q = self.ik(start + f * (end - start), hand_start + f * (hand - hand_start))
                yield q, stage
            start = end
