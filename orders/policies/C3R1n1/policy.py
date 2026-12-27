"""C3. Deterministic two-channel pinch with a shared thumb.

World axes are used throughout. Convert the public drawings to mm for hand
geometry and convert all palm targets back to metres before calling Robot.
"""
import numpy as np
from robot import DOWN, Robot, rx


def plan(order, *, lateral=5.0, z=184.0, a=1.69, u=-0.125, ty=42.0,
         retreat=11.0, gap=3.0):
    """Build keyframes. Keyword overrides are for offline ablations only."""
    width, depth, height = 1000 * np.asarray(order["drawings"][0][0][1])
    x, y = 1000 * np.asarray(order["stands"][0][:2])
    gx, gy = 1000 * np.asarray(order["stands"][2][:2])
    bx, by = 1000 * np.asarray(order["bins"]["return"][:2])
    fx, fy = 1000 * np.asarray(order["bins"]["goal"][:2])

    # At -0.25 rad pitch, the front of the thumb is about 42 mm from the
    # palm along y. Middle pad y is 81.9 mm at q1=1.30, q1+q2=1.75.
    # Change gap by moving q1 and counter-rotating q2 (55 mm/rad).
    orientation = rx(-0.25) @ DOWN
    middle = 1.30 + (81.9 - ty - depth) / 55.0

    def finger(base, load):
        # Approximate servo deflection at the two joints. A negative load
        # gives free clearance. The coefficients do not measure contact force.
        return [base + 0.0053 * load, 1.75 - base + 0.0034 * load]

    def hand(thumb_load, red_load, other_load):
        # The thumb touches red with the knuckle as well as the pad. Index
        # and little finger stay open. Middle retains red during exchange.
        return np.array([
            a, 0.45 + 0.005 * thumb_load, u + 0.003 * thumb_load,
            0.0, *finger(middle - 0.010, -7),
            *finger(middle, red_load),
            *finger(middle - 0.052, other_load),
            *finger(middle - 0.104, -7),
        ])

    pre = hand(-9, -8, -8)
    pair = hand(4, 2, 2)
    single = hand(2, 2, -9)
    opened = hand(-8, -9, -9)

    # In hand coordinates the seam is at x=6 mm. The right-hand slot
    # is used first for blue and then for green. Keep blue centred in return.
    half_pitch = (width + 3.0) / 2
    seam = 6.0
    center = ty + depth / 2
    pick_z = z + (height - 59.0) / 2
    first = np.array([x + half_pitch - seam, y - center, pick_z])
    recycle = np.array([bx - seam - half_pitch, by - center, pick_z - 19])
    separated = recycle - [retreat, 0, 0]
    # Leave extra space for the retained part and for the closed thumb.
    second = np.array([gx - seam - half_pitch - gap, gy - center - 3, pick_z + 1])
    goal = np.array([fx - seam, fy - center, pick_z - 21])
    lift = np.array([0, 0, 68])
    side = np.array([lateral, 0, 0])

    steps = []

    def add(ticks, palm, fingers, name):
        steps.append((ticks, palm / 1000, orientation, fingers, name))

    add(40, first + lift, pre, "approach")
    add(35, first, pre, "descend")
    add(7, first, pre, "align")
    add(20, first, pair, "pinch")
    add(6, first, pair, "grasp")
    add(35, first + lift, pair, "lift")
    add(70, recycle + lift, pair, "gate1")
    add(30, recycle, pair, "lower")
    add(9, recycle, pair, "rest")
    add(15, separated, single, "exchange")
    add(10, separated, single, "hold")
    add(35, separated + lift, single, "raise")
    add(60, second + lift, single, "fetch")
    # Red can pitch under gravity. Pass its bottom corner to the left of
    # the top of green, then move horizontally at green's grasp height.
    add(40, second - side, single, "approach2")
    if lateral:
        add(16, second, single, "insert")
    add(8, second, single, "align2")
    add(18, second, pair, "pinch2")
    add(6, second, pair, "grasp2")
    add(35, second + lift, pair, "lift2")
    add(65, goal + lift, pair, "gate2")
    add(30, goal, pair, "lower2")
    add(9, goal, pair, "rest2")
    add(16, goal, opened, "release")
    add(8, goal, opened, "clear")
    add(45, goal + lift * 1.7, opened, "withdraw")
    return steps


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.path = None

    def start(self, command, steps):
        self.path = iter(steps)
        self.q = np.array(command, dtype=float, copy=True)
        self.tick = self.duration = 0

    def step(self, o):
        if self.path is None:
            self.start(o["cmd"], plan(o["order"]))

        # Advance once per actual decision. Delayed calls extend the motion
        # instead of jumping ahead of the current servo command.
        if self.tick == self.duration:
            segment = next(self.path, None)
            if segment is None:
                return self.q.copy(), "done"
            self.duration, self.p, self.R, self.fingers, self.phase = segment
            self.q0 = self.q.copy()
            self.p0 = self.robot.fk(self.q0)[0]
            self.travel = np.linalg.norm(self.p0 - self.p) > 1e-7
            if self.phase == "approach":
                self.ready = self.robot.ik(self.p, self.R, self.q0)
            self.tick = 0

        self.tick += 1
        v = self.tick / self.duration
        blend = v * v * (3 - 2 * v)
        if self.phase == "approach":
            # Initial reorientation is in free space.
            self.q[:7] = self.q0[:7] + (self.ready - self.q0[:7]) * blend
        elif self.tick == 1 or self.travel:
            motion = blend
            if self.phase == "exchange" and self.travel:
                # Let the ring finger unload first. Move red aside before
                # blue can rock back towards red on landing in the tray.
                w = min(1.0, max(0.0, (self.tick - 5) / 8))
                motion = w * w * (3 - 2 * w)
            point = self.p0 + (self.p - self.p0) * motion
            self.q[:7] = self.robot.ik(point, self.R, self.q)
        self.q[7:] = self.q0[7:] + (self.fingers - self.q0[7:]) * blend
        return self.q.copy(), self.phase
