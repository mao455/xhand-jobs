"""C2. Two independent opposing finger pairs on a common wrist trajectory."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot import Robot


_TABLE = json.loads((Path(__file__).resolve().parent / "bundle/grips.json").read_text())
GRIPS = {int(w): tuple(map(np.array, data)) for w, data in _TABLE.items()}


def grasp_for(width):
    """Return palm orientation, palm-to-top offset and open/closed finger angles."""
    mm = round(width * 1000, 6)
    if mm in GRIPS:
        return GRIPS[mm]
    # The factory produces 36, 38 and 40 mm. Allow drawings in between too.
    lo = 36 if mm < 38 else 38
    a, b = GRIPS[lo], GRIPS[lo + 2]
    f = (mm - lo) / 2
    return (a[0], *(x + f * (y - x) for x, y in zip(a[1:], b[1:])))


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.plan = None

    def _move(self, name, frames, position, hand):
        """A cubic ramp per movement. Keep the previous IK solution as seed."""
        start, initial = self.position, self.command[7:].copy()
        base = self.orientation
        turn = Rotation.from_matrix(self.target_R @ base.T).as_rotvec()
        moving = not np.array_equal(start, position)
        for i in range(1, frames + 1):
            t = i / frames
            f = t * t * (3 - 2*t)
            if moving:
                pos = start + f * (position - start)
                rotation = Rotation.from_rotvec(f * turn).as_matrix() @ base
                self.command[:7] = self.robot.ik(pos, rotation, self.command)
            self.command[7:] = initial + f * (hand - initial)
            yield name
        self.position = position
        self.orientation = self.target_R

    def _run(self, order):
        stands = np.asarray(order["stands"])
        x, y, _, _, top = stands.mean(axis=0)
        _, width, height = order["drawings"][0][0][1]
        self.target_R, offset, opened, closed = grasp_for(width)
        pick = np.array([x, y, top + height]) - offset
        high = pick + [0., 0., .073]
        scan = np.array([*order["scan"][:2], top + height + .073]) - offset

        yield from self._move("approach", 52, high, opened)
        yield from self._move("descend", 38, pick, opened)
        yield from self._move("pinch", 20, pick, closed)
        yield from self._move("preload", 8, pick, closed)
        yield from self._move("lift", 30, high, closed)
        yield from self._move("to_scan", 40, scan, closed)
        while not self.events["registered"]:
            yield "read"

        # The public C2 assembly puts part i on stand i. The index/middle
        # pair holds the low-x part. The ring/pinky pair holds the high-x part.
        color = self.events["inspect"]
        idx = order["colors"].index(color)
        left = stands[idx, 0] < x
        fingers = slice(3, 8) if left else slice(8, 12)
        partial = closed.copy()
        partial[fingers] = opened[fingers]
        # The two suspended parts swing slightly apart. Center the falling
        # piece and leave the other suspended above the inside of the bin.
        correction = .027 if left else -.027

        def drop_point(which, dx, clearance):
            bx, by, _, _, floor, _ = order["bins"][which]
            return np.array([bx + dx, by, floor + height + clearance]) - offset

        test = drop_point("test", correction, .022)
        release = drop_point("release", -correction, .020)
        yield from self._move("to_test", 64, test, closed)
        yield from self._move("brake", 10, test, closed)
        yield from self._move("inspect_" + color, 16, test, partial)
        yield from self._move("settle_test", 76, test, partial)
        yield from self._move("clear_test", 25, test + [0., 0., .059], partial)
        yield from self._move("transfer", 67, release + [0., 0., .061], partial)
        yield from self._move("lower", 28, release, partial)
        yield from self._move("brake", 10, release, partial)
        yield from self._move("let_go", 16, release, opened)
        yield from self._move("withdraw", 45, release + [0., 0., .12], opened)
        yield from self._move("settle_both", 45, self.position, opened)
        while True:
            yield "done"

    def step(self, o):
        self.events = o["events"]
        if self.plan is None:
            self.command = np.array(o["cmd"], dtype=float)
            self.position, self.orientation = self.robot.fk(self.command)
            self.plan = self._run(o["order"])
        phase = next(self.plan)
        return self.command.copy(), phase
