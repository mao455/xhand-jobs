"""C1 controller. The hand brackets both blocks along the line of stands."""
import numpy as np

from fingers import GRIPS
from robot import DOWN, Robot, rx, rz


def finger_model(width_mm):
    """Palm offset, tangent posture, opening per mm and closing bias per N."""
    # The stock sizes are the interpolation knots. Keep fractional dimensions
    # usable as well if drawings between knots are supplied.
    width = np.clip(width_mm, 28., 32.)
    lo = 28 if width <= 30. else 30
    u = (width - lo) / 2.
    return tuple((1. - u) * np.asarray(a) + u * np.asarray(b)
                 for a, b in zip(GRIPS[lo], GRIPS[lo + 2]))


def blend(a, b, seconds, phase):
    """One target per callback with zero endpoint velocity and acceleration."""
    frames = round(60 * seconds)
    for step in range(1, frames + 1):
        t = step / frames
        s = t*t*t * (10. + t * (-15. + 6.*t))
        yield a + (b - a) * s, phase


class Policy:
    streams = ()

    # Vertical offsets in mm. Force is the nominal preload in the linearized
    # finger model. Compliance reduces the actual pinch force.
    height = 30
    lift = 58
    clearance = 4
    force = 3.0
    crossing_seconds = 2.

    def __init__(self):
        self.robot = Robot()
        self.plan = None

    def motion(self, order, start):
        width = 1000. * order['drawings'][0][0][1][0]
        offset, tangent, spread, bias = finger_model(width)
        opened = tangent + 6. * spread
        closed = tangent + self.force * bias

        # Rotate the opposition axis (+y in the fit) to world +x. Use the
        # midpoint of the stand tops and the centre of the tray floor.
        yaw = rz(-np.pi / 2)
        rotation = yaw @ rx(-.30) @ DOWN
        source = np.mean(order['stands'], axis=0)[[0, 1, 4]]
        goal = np.array(order['bins']['goal'])[[0, 1, 4]]
        base = source - yaw @ offset * .001 + [0, 0, self.height * .001]
        above = base + [0, 0, .105]
        top = base + [0, 0, self.lift * .001]
        end = top + (goal - source) * [1, 1, 0]
        dest = base + (goal - source) + [0, 0, self.clearance * .001]

        # Warm-start each IK solve on the preceding branch of the 7-axis arm.
        arm = self.robot.ik(above, rotation, start[:7])

        def line(a, b, seconds, hand, phase):
            nonlocal arm
            for point, label in blend(a, b, seconds, phase):
                arm = self.robot.ik(point, rotation, arm)
                yield np.r_[arm, hand], label

        yield from blend(start, np.r_[arm, opened], 1.6, 'reach')
        yield from line(above, base, 1., opened, 'lower')
        # Close the gap on the stands first. Then load both outer faces.
        yield from blend(np.r_[arm, opened], np.r_[arm, tangent], .68, 'gather')
        yield from blend(np.r_[arm, tangent], np.r_[arm, closed], .20, 'squeeze')
        yield from line(base, top, .75, closed, 'lift')
        yield from line(top, end, self.crossing_seconds, closed, 'cross')
        yield from line(end, dest, .95, closed, 'set')
        yield from blend(np.r_[arm, closed], np.r_[arm, opened], .42, 'release')
        yield from line(dest, dest + [0, 0, .115], 1., opened, 'retract')
        while True:
            yield np.r_[arm, opened], 'done'

    def step(self, o):
        # Advance one sample at a time, so a late callback extends the hold
        # at the last command and never skips a waypoint during contact.
        if self.plan is None:
            self.plan = self.motion(o['order'], np.array(o['cmd'], dtype=float))
        return next(self.plan)
