"""C3 single-hand changeover. Deployment inputs are the public order and call clock."""
import numpy as np

from arm_ik import HOME, ik

# Palm +y points towards the table, -z towards the four fingers.
_PITCH = -0.08
_C, _S = np.cos(_PITCH), np.sin(_PITCH)
PALM = np.array([[-1., 0., 0.], [0., _S, -_C], [0., -_C, -_S]])


def grips(depth):
    """Joint targets for two independent finger groups sharing one thumb pad.

    depth is the part's dimension along world y in mm. At the nominal angles
    the four pad planes have the listed y offsets in the pitched grasp frame.
    Each first flexion joint closes about 79 mm/rad near this pose.
    """
    touch = np.array([1.63, .10, 1.62, .058, 1., .75, 1., .75, .94, .81, .87, .88])
    flex = [4, 6, 8, 10]
    planes = np.array([115.76, 116.346, 116.259, 116.523])
    touch[flex] += (planes - 77.95 - depth) / 79.

    spread = touch.copy()
    spread[1] -= .105
    spread[flex] -= .080

    # The extra closure deflects the position servos under load. Keep the
    # outer fingers engaged without twisting the two pieces into each other.
    pair = touch.copy()
    pair[1] += .024
    pair[flex] += [.040, .030, .045, .039]
    single = pair.copy()
    single[[8, 10]] = spread[[8, 10]]
    carry = single.copy()
    carry[4] += .010  # reinforce the index once the blue piece is clear
    new_pair = carry.copy()
    new_pair[[8, 10]] = touch[[8, 10]] + [.057, .062]
    return spread, touch, pair, single, carry, new_pair


def schedule(order):
    """Return segments (calls, palm goal in metres, finger angles, stage)."""
    red, blue, green = np.asarray(order["stands"], dtype=float) * 1000.
    recycle = np.asarray(order["bins"]["return"], dtype=float) * 1000.
    goal = np.asarray(order["bins"]["goal"], dtype=float) * 1000.
    _, depth, height = np.asarray(order["drawings"][0][0][1]) * 1000.
    spread, touch, pair, single, carry, new_pair = grips(depth)

    half_pitch = (blue[0] - red[0]) * .5
    # Plan in mm about the midpoint of a pair. The x offset places the
    # narrow gap between the pieces across the distal thumb pad.
    def palm(x, y, bottom):
        return .001 * np.array([x - 6.8, y - (77.95 + depth/2), bottom + height/2 + 96.])

    pick = palm(red[0] + half_pitch, red[1], red[4])
    drop = palm(recycle[0] - half_pitch, recycle[1], recycle[4] + 22.)
    away = drop - np.array([.010, .007, 0.])
    # Extra lateral clearance for the small yaw of the retained red piece.
    receive = palm(green[0] - half_pitch - 3.5, green[1], green[4])
    approach = receive - np.array([.001, .004, 0.])
    finish = palm(goal[0], goal[1], goal[4] + 12.)
    up = np.array([0., 0., .070])

    return [
        (55, pick + up, spread, 'approach'),
        (35, pick, spread, 'descend'),
        (8, pick, spread, 'align'),
        (18, pick, touch, 'touch'),
        (12, pick, pair, 'grip'),
        (8, pick, pair, 'squeeze'),
        (32, pick + up, pair, 'lift'),
        (78, drop + 1.45*up, pair, 'first'),
        (38, drop, pair, 'return'),
        (8, drop, pair, 'steady'),
        # Start moving away at partial opening, so the red piece clears
        # the landing blue piece before its first impact with the base.
        (4, drop, pair + .26*(single - pair), 'blue'),
        (6, away, single, 'blue'),
        (14, away, carry, 'free'),
        (36, away + 1.45*up, carry, 'raise'),
        (60, approach + up, carry, 'exchange'),
        (35, approach, carry, 'green'),
        (12, receive, carry, 'bracket'),
        (16, receive, new_pair, 'grip2'),
        (8, receive, new_pair, 'steady2'),
        (32, receive + up, new_pair, 'lift2'),
        (72, finish + 1.45*up, new_pair, 'second'),
        (38, finish, new_pair, 'goal'),
        (8, finish, new_pair, 'rest'),
        (16, finish, spread, 'release'),
        (12, finish, spread, 'clear'),
        (45, finish + 2*up, spread, 'withdraw'),
    ]


class Policy:
    streams = ()

    def __init__(self):
        self.plan = None
        self.index = 0
        self.tick = 0
        self.q = HOME.copy()
        self.hand = self.q[7:]

    def step(self, o):
        if self.plan is None:
            self.plan = schedule(o['order'])
            self.entry = ik(self.plan[0][1], PALM, HOME)
        if self.index == len(self.plan):
            return self.q.copy(), 'done'

        # Advance once per decision so a delayed callback cannot skip
        # a grasp or introduce a large jump in the next absolute target.
        count, pos, hand, phase = self.plan[self.index]
        self.tick += 1
        t = self.tick / count
        alpha = t*t*(3. - 2.*t)
        if self.index == 0:
            arm = HOME[:7] + alpha*(self.entry - HOME[:7])
        elif np.array_equal(self.origin, pos):
            arm = self.q[:7]
        else:
            arm = ik(self.origin + alpha*(pos - self.origin), PALM, self.q)
        self.q = np.concatenate((arm, self.hand + alpha*(hand - self.hand)))
        if self.tick == count:
            self.index += 1
            self.tick = 0
            self.origin, self.hand = pos, hand
        return self.q.copy(), phase
