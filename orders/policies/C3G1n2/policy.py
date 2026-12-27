"""C3. Opposed index/middle and ring/little grips on vertical stock."""
import numpy as np
from robot import Robot, DOWN, rz, rx


# Angles at first contact with the nominal y faces, from fingers.Grip.
# Rows are for 36, 38, 40 mm wide workpieces. Columns are proximal
# flexion for index, middle, ring and little finger, respectively.
_CONTACT = np.array([
    [1.5050335546, .1507988432, 1.7380850239, .3608546618],
    [1.5298774767, .1110037789, 1.7595676172, .3319537756],
    [1.5545464301, .0678203296, 1.7807446397, .3020073798],
])
_ANGLE = rz(.30) @ rx(-.36)
_ORIENTATION = _ANGLE @ DOWN
# Vector from the palm frame origin to a reference point on the two tops.
_OFFSET = _ANGLE @ [0., .108, -.0065] + [0., .014, -.043]


def fingers(width):
    i, m, r, l = [np.interp(width, (.036, .038, .040), col)
                  for col in _CONTACT.T]
    # The backs of index and ring meet the near edges. The distal pads
    # of middle and little face them on the other side. Keep the thumb clear.
    touch = np.array([.95, -.32, .25, 0., i, .17, m, 1.34-m, r, .17, l, 1.34-l])
    opened, closed = touch.copy(), touch.copy()
    opened[4:] += np.tile([.083, 0., -.018, -.15], 2)
    closed[4:] += 7 * np.tile([-.00265, 0., .0033, .0032], 2)
    exchange = closed.copy()
    exchange[-4:] = opened[-4:]
    return opened, closed, exchange


def route(order):
    """Each endpoint specifies duration in control calls, tool xyz, hand, label."""
    stands = np.asarray(order['stands'])
    _, width, height = order['drawings'][0][0][1]
    opened, closed, exchange = fingers(width)
    start = np.r_[stands[:2, :2].mean(axis=0), stands[0, 4]+height]
    blue = np.array(order['bins']['return'])
    goal = np.array(order['bins']['goal'])
    drop = np.r_[blue[:2]-[.018, 0.], blue[4]+height+.014]
    # Leave extra clearance for the hanging red part at the second pickup.
    pitch = stands[1, 0]-stands[0, 0]
    green = np.r_[stands[2, :2]-[pitch/2+.006, 0.], stands[2, 4]+height]
    finish = np.r_[goal[:2], goal[4]+height+.014]
    travel_z = start[2]+.065
    return [
        (85, start+[0, 0, .090], opened, 'approach'),
        (48, start, opened, 'align_pair'),
        (10, start, opened, 'settle_pair'),
        (21, start, closed, 'grasp_pair'),
        (5, start, closed, 'preload_pair'),
        (38, start+[0, 0, .065], closed, 'lift_pair'),
        (78, np.r_[drop[:2], travel_z], closed, 'gate_red_blue'),
        (40, drop, closed, 'lower_blue'),
        (18, drop, exchange, 'return_blue'),
        (35, drop+[0, 0, .070], exchange, 'lift_red'),
        (64, green+[0, 0, .050], exchange, 'transfer_red'),
        (34, green, exchange, 'align_green'),
        (10, green, exchange, 'settle_green'),
        (21, green, closed, 'grasp_green'),
        (5, green, closed, 'preload_green'),
        (38, green+[0, 0, .065], closed, 'lift_green'),
        (78, np.r_[finish[:2], travel_z], closed, 'gate_red_green'),
        (40, finish, closed, 'lower_pair'),
        (18, finish, opened, 'deliver_pair'),
        (40, finish+[0, 0, .090], opened, 'retreat'),
        (15, finish+[0, 0, .090], opened, 'clear'),
    ]


def commands(robot, order, initial):
    """Interpolate the approach in joint space, subsequent moves in XYZ."""
    q = np.array(initial, dtype=float)
    last = None
    for count, xyz, hand, phase in route(order):
        dest = xyz - _OFFSET
        begin = q.copy()
        if last is None:
            end = robot.ik(dest, _ORIENTATION, q)
        for k in range(1, count+1):
            t = k/count
            u = t**3 * (10 - 15*t + 6*t*t)
            if last is None:
                arm = begin[:7] + u*(end-begin[:7])
            elif np.array_equal(last, dest):
                arm = begin[:7]
            else:
                arm = robot.ik(last + u*(dest-last), _ORIENTATION, q)
            q = np.concatenate((arm, (1-u)*begin[7:] + u*hand))
            yield q.copy(), phase
        last = dest
    while True:
        yield q.copy(), 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.plan = None

    def step(self, o):
        if self.plan is None:
            self.plan = commands(self.robot, o['order'], o['cmd'])
        return next(self.plan)
