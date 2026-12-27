"""C2. The first path ends at the reader. Only its receipt creates a delivery path."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from motion import IK, smooth


PINCH = json.loads((Path(__file__).with_name("bundle") / "pinch.json").read_text())


def pinch(depth):
    """Interpolate the jaw geometry in sample depth, with knots at 36, 38, 40 mm."""
    u = min(40., max(36., 1000 * depth))
    if str(round(u)) in PINCH and abs(u - round(u)) < 1e-8:
        return [np.array(v) for v in PINCH[str(round(u))]]
    lo = 36 if u < 38 else 38
    r = (u - lo) / 2
    return [(1-r)*np.array(a) + r*np.array(b)
            for a, b in zip(PINCH[str(lo)], PINCH[str(lo+2)])]


class Policy:
    streams = ()

    def __init__(self):
        self.ik = IK()
        self.phase = "start"
        self.tick = 0

    def pickup(self, o):
        order = o["order"]
        self.colors = list(order["colors"])
        self.bins = order["bins"]
        stand = np.mean(order["stands"], axis=0)
        width, depth, height = order["drawings"][0][0][1]
        self.half_pitch = (width + .003) / 2
        center = stand[[0, 1, 4]]
        center[2] += height / 2
        # The reference point follows the midpoint of the two nominal sample centers.
        self.base_R, offset_mm, self.pre, contact, self.closed, self.per_mm = pinch(depth)
        self.offset = offset_mm * .001
        self.angle = 0.
        self.roll = 0.
        # Leave the index and little finger clear of the two outer edges.
        contact[4:6] = self.closed[4:6]
        contact[10:] = self.closed[10:]
        self.start = np.array(o["cmd"])
        self.arm = self.start[:7]
        self.hand = self.start[7:]
        self.pos = center + [0, 0, .103]
        scan_y = order["scan"][1] - .005
        # Each entry gives phase, controller ticks, midpoint goal and hand goal.
        # None keeps that component at its last target.
        self.todo = [
            ("approach", 54, self.pos, self.pre),
            ("descend", 58, center, self.pre),
            ("settle", 13, None, None),
            ("contact", 20, None, contact),
            ("squeeze", 12, None, self.closed),
            ("load", 8, None, None),
            ("raise", 35, center + [0, 0, .045], None),
            ("scan", 64, [center[0], scan_y, .117], None),
        ]

    def deliver(self, color):
        index = self.colors.index(color)
        side = 1 - 2*index  # +x when retaining the right sample
        x, y = self.bins["test"][:2]
        x += side * self.half_pitch
        self.roll = -side * .26
        # Open the middle or ring finger. Keep the other servo pair and thumb loaded.
        held = self.closed.copy()
        finger = slice(6 + 2*index, 8 + 2*index)
        held[finger] -= 14 * self.per_mm[finger]
        a, b = self.bins["release"][:2]
        # A single sample rotates about its pinch and tends to settle on its side.
        a -= side * .031
        self.todo = [
            ("test", 86, [x, y, .100], None),
            ("lower", 32, [x, y, .064], None),
            ("pause", 12, None, None),
            ("select", 17, [x + side*.027, y, .069], held),
            # Give the suspended sample room to swing as the wrist levels.
            ("wait", 60, [x + side*.043, y, .069], None),
            ("clear", 36, [x + side*.043, y, .122], None),
            ("across", 86, [a, b, .116], None),
            ("lower2", 35, [a, b, .065], None),
            ("pause2", 12, None, None),
            ("open", 18, None, self.pre),
            ("settle2", 16, None, None),
            ("withdraw", 57, [a, b, .193], None),
        ]

    def begin_segment(self):
        self.phase, self.length, pos, hand = self.todo.pop(0)
        self.p0, self.h0, self.r0 = self.pos, self.hand, self.angle
        self.p1 = np.array(pos) if pos is not None else self.p0
        self.h1 = np.array(hand) if hand is not None else self.h0
        self.r1 = {"test": self.roll, "clear": 0.}.get(self.phase, self.angle)
        if self.phase == "approach":
            self.q1 = self.ik.solve(self.pos - self.offset, self.base_R, self.arm)

    def step(self, o):
        if self.phase == "start":
            self.pickup(o)
        if self.tick == 0:
            if not self.todo:
                if self.phase in ("scan", "read"):
                    self.phase = "read"
                    if not o["events"]["registered"]:
                        return np.concatenate((self.arm, self.hand)), "read"
                    self.deliver(o["events"]["inspect"])
                else:
                    return np.concatenate((self.arm, self.hand)), "done"
            self.begin_segment()

        self.tick += 1
        r = smooth(self.tick / self.length)
        self.hand = self.h0 + (self.h1 - self.h0) * r
        # Let the selected finger unload first. Then move away from the falling part
        # so it cannot prop up the retained part when it settles on the test floor.
        if self.phase == "select":
            r = smooth(max(0, (self.tick - 4) / (self.length - 4)))
        self.pos = self.p0 + (self.p1 - self.p0) * r
        if self.phase == "approach":
            self.arm = self.start[:7] + (self.q1 - self.start[:7]) * r
        elif self.p1 is not self.p0:
            self.angle = self.r0 + (self.r1 - self.r0) * r
            turn = Rotation.from_rotvec([0, self.angle, 0]).as_matrix()
            self.arm = self.ik.solve(self.pos - turn @ self.offset, turn @ self.base_R, self.arm)

        if self.tick == self.length:
            self.tick = 0
        return np.concatenate((self.arm, self.hand)), self.phase
