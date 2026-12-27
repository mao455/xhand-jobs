"""C4 simultaneous transport by opposing the two end faces of the row."""
import json
from pathlib import Path

import numpy as np

from robot import DOWN, Robot, rx, rz


def ease(count):
    """Cubic interpolation with zero velocity at both endpoints."""
    for i in range(1, count + 1):
        u = i / count
        yield u * u * (3 - 2 * u)


def finger_poses(table, width):
    """Return four calibrated joint vectors for the packed width in metres."""
    widths = sorted(map(int, table))
    mm = np.clip(width * 1000, widths[0], widths[-1])
    k = min(np.searchsorted(widths, mm), len(widths) - 1)
    if k == 0:
        return np.asarray(table[str(widths[0])])
    left, right = widths[k - 1:k + 1]
    t = (mm - left) / (right - left)
    return (1 - t) * np.asarray(table[str(left)]) + t * np.asarray(table[str(right)])


def motion(robot, order, initial, calibration, height=.026, preload=4.):
    """Generate one absolute setpoint per callback, even if a callback was late."""
    yaw = rz(np.pi / 2)
    rotation = yaw @ rx(calibration['pitch']) @ DOWN
    offset = yaw @ np.asarray(calibration['offset_m'])
    width = sum(drawing[0][1][0] for drawing in order['drawings'])
    opened, touch, packed, per_newton = finger_poses(calibration['poses'], width)
    grip = packed + preload * per_newton

    x, y, _, _, support = order['stands'][1]
    gx, gy, _, _, bottom, _ = order['bins']['goal']
    pick = np.array([x, y, support + height])
    approach = pick + [0, 0, .126]
    raised = pick + [0, 0, .040]
    above = np.array([gx, gy, raised[2]])
    release = np.array([gx, gy, bottom + height + .006])
    withdrawn = release + [0, 0, .140]
    q = initial.copy()

    def blend(n, target, name):
        nonlocal q
        start = q
        for u in ease(n):
            q = (1 - u) * start + u * target
            yield q.copy(), name

    def hand(n, fingers, name):
        yield from blend(n, np.r_[q[:7], fingers], name)

    def line(n, a, b, fingers, name):
        for u in ease(n):
            p = (1 - u) * a + u * b
            q[:7] = robot.ik(p - offset, rotation, q[:7])
            q[7:] = fingers
            yield q.copy(), name

    ready = robot.ik(approach - offset, rotation, q[:7])
    yield from blend(62, np.r_[ready, opened], 'aim')
    yield from line(45, approach, pick, opened, 'reach')
    yield from hand(10, opened, 'wait')
    yield from hand(17, touch, 'touch')
    yield from hand(42, packed, 'slide')
    yield from hand(12, grip, 'grip')
    yield from hand(10, grip, 'hold')
    yield from line(32, pick, raised, grip, 'up')
    yield from line(90, raised, above, grip, 'move')
    yield from line(44, above, release, grip, 'place')
    yield from hand(10, grip, 'settle')
    yield from hand(10, packed, 'unload')
    yield from hand(27, opened, 'open')
    yield from line(49, release, withdrawn, opened, 'retreat')
    while True:
        yield q.copy(), 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        path = Path(__file__).resolve().parent / 'bundle' / 'pinch.json'
        self.calibration = json.loads(path.read_text())
        self.plan = None

    def step(self, o):
        if self.plan is None:
            self.plan = motion(self.robot, o['order'], np.asarray(o['cmd'], dtype=float),
                               self.calibration)
        return next(self.plan)
