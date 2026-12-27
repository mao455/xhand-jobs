"""Cartesian paths for a right XHand grasp on a 24 mm square shaft."""
import numpy as np
from scipy.interpolate import CubicSpline
from robot import DOWN, rx, rz

# Measured on the convex pieces of the fingertips. The thumb is on -y
# of the tool frame. The middle and ring fingers straddle the thumb in x.
TOUCH = np.array([1.67, -.16, 1.54, 0., .2, .4, 1.61777, .05223,
                  1.56379, .10621, .2, .4])
# Approximate changes per mm of opening on each side and per N of preload.
OPEN = np.array([0., -.016, 0., 0., 0., 0., -.011, -.005, -.011, -.005, 0., 0.])
SQUEEZE = np.array([.0002, .0035, .0002, 0., 0., 0., .003, .0019, .003, .0019, 0., 0.])
PINCH_OFFSET = np.array([.006, .062824, -.114166])
GRIP = np.array([.019, 0., .0018])


class Unreachable(ValueError):
    """A proposed motion could not be executed within the servo limits."""


class Path:
    """Build smooth 60 Hz targets. Use the previous IK solution as the seed."""
    def __init__(self, robot, q, orientation, offset):
        self.robot = robot
        self.q = q.copy()
        self.orientation = orientation
        self.offset = offset
        self.actions = []

    def _segment(self, name, seconds, waypoints):
        n = round(seconds * 60)
        t = np.arange(1, n + 1) / n
        curve = CubicSpline(np.linspace(0, 1, len(waypoints)), waypoints)
        values = curve(t*t*(3-2*t))
        steps = np.abs(np.diff(values, axis=0, prepend=self.q[None, :]))
        if (not np.isfinite(values).all() or
                np.any(steps[:, :7] > 3/60) or np.any(steps[:, 7:] > 5/60) or
                np.any(values < self.robot.lo) or np.any(values > self.robot.hi)):
            raise Unreachable(name)
        self.actions.extend((v, name) for v in values)
        self.q = waypoints[-1]

    def _solve(self, target, seed):
        pos = target - self.offset
        arm = self.robot.ik(pos, self.orientation, seed)
        actual, axes = self.robot.fk(arm)
        if (np.linalg.norm(pos-actual) > 2e-5 or
                np.linalg.norm(self.orientation-axes) > 2e-4):
            raise Unreachable('IK residual')
        return arm

    def approach(self, target, hand):
        arm = self._solve(target, self.q)
        # Joint-space travel high above all three tools.
        duration = max(1.3, .86 * np.max(np.abs(arm - self.q[:7])))
        self._segment('approach', duration, [self.q, np.r_[arm, hand]])

    def line(self, name, seconds, target):
        start = self.robot.fk(self.q)[0] + self.offset
        n = 1 + int(np.linalg.norm(target - start) * 85)
        waypoints = [self.q]
        for p in np.linspace(start, target, n+1)[1:]:
            arm = self._solve(p, waypoints[-1])
            waypoints.append(np.r_[arm, self.q[7:]])
        self._segment(name, seconds, waypoints)

    def hold(self, name, seconds, hand=None):
        end = self.q if hand is None else np.r_[self.q[:7], hand]
        self._segment(name, seconds, [self.q, end])


def delivery(robot, q, pose, destination):
    """Move the scoop's nominal centre, leaving room for a little head droop."""
    pick, yaw = pose
    axes = rz(yaw)
    path = Path(robot, q, axes @ rx(-.18) @ DOWN, axes @ (PINCH_OFFSET - GRIP))
    above = np.r_[pick[:2], .115]
    # The head makes first contact on release. Allow for the measured
    # displacement towards the handle as it settles flat.
    place = np.r_[destination[:2], destination[4] + .034] - axes[:, 0]*.004
    over_bin = np.r_[place[:2], above[2]]
    path.approach(above, TOUCH + 1.45*OPEN)
    path.line('descend', .95, pick)
    path.hold('settle', .20)
    path.hold('close', .30, TOUCH + 4*SQUEEZE)
    path.hold('pinch', .20)
    path.line('lift', .82, above)
    path.line('carry', 1.85, over_bin)
    path.line('lower', .82, place)
    path.hold('steady', .18)
    path.hold('release', .32, TOUCH + 3*OPEN)
    path.line('withdraw', .82, over_bin)
    path.hold('wait', .65)
    return path.actions


def make_room(robot, q, green, width, sign, stroke):
    """For close side-by-side scoops, push an inside wall with the middle finger."""
    p, yaw = green
    axes = rz(yaw)
    turn = axes @ rz(np.pi if sign > 0 else 0)
    path = Path(robot, q, turn @ rx(-.45) @ DOWN, turn @ [-.004, .091, -.145])
    hand = np.array([1.67, -.1, 1.7, 0., .2, .3, 1.1, .2, .2, .3, .2, .3])
    begin = p + axes @ [-.023, 0., .005]
    # Allow 5 mm for wall and 10 mm from digit centre to finger pad.
    finish = begin + axes[:, 1]*sign*(width*.5 - .015 + stroke)
    path.approach(begin + [0, 0, .095], hand)
    path.line('insert', .9, begin)
    path.hold('pause', .17)
    path.line('slide', 1.1, finish)
    path.hold('pause', .17)
    path.line('retract', 1., finish + [0, 0, .095])
    path.hold('pause', .17)
    return path.actions
