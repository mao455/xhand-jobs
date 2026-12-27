"""J2, v3. A new instance has no knowledge of previous orders.

Look -> approach/return -> pinch -> lift -> check load.
Confirmed empty -> open above source -> remeasure and retry once.
Otherwise -> carry -> lower -> release -> retract -> inspect slot.
Only repeat a placement when the original part is visibly back at the
source and the destination is clear. End the queue above the receiving cups.
"""
import numpy as np
from robot import Robot
from geometry import planes

VERSION = 3
# Differential finger kinematics at 32 mm. Open by ~4 mm on either
# side, moving both joints on each finger to limit vertical scrubbing.
OPEN = np.array([.016, -.073, .073, 0, 0, 0, -.041, -.022, -.04, -.03, 0, 0])
HIGH = .157
PINCH = .057
DROP = .063
SLOTS = {1: (0,), 2: (-.039, .039), 3: (-.064, 0, .064)}


def jobs(order):
    red, blue, green = np.asarray(order['stations'])
    for count, sign, dst in zip(order['counts'][1:], (-1, 1), (blue, green)):
        for j, slot in enumerate(SLOTS[count]):
            # Outside column, inside column, then other row of inside column.
            x = (1.5 if j == 0 else .5) * sign * .061
            y = .063 if j < 2 else -.063
            yield red + [x, y], dst + [slot, 0]


def localize(xy, clouds, labels):
    """Assign the known cell, refine from its visible upper shaft."""
    for name in labels:
        p = clouds[name]
        if len(p) < 20:
            continue
        hi = p[(p[:, 2] > .063) & (p[:, 2] < .078), :2]
        if len(hi) < 12 or np.max(abs(np.median(hi, axis=0) - xy)) > .026:
            continue
        a, b = np.quantile(hi, [.015, .985], axis=0)
        if np.all((b-a) > [.035, .027]):
            return name, xy + np.clip((a+b)/2 - xy, -.0045, .0045)
        return name, xy
    return None, xy


def near(p, xy):
    if len(p) < 16:
        return False
    return np.max(abs(np.median(p[:, :2], axis=0) - xy)) < .029


def smooth(t):
    return t*t*t*(10 + t*(6*t - 15))


class Policy:
    def __init__(self):
        self.robot = Robot()
        self.R, self.offset, _, self.touch, dq = planes(
            self.robot, .032, pitch=-.022, spacing=.005)
        self.pre = self.touch + OPEN
        self.hold = self.touch + 6.5*dq
        self.plan = None
        self.checks = []

    def move(self, phase, frames, point=None, hand=None):
        # Count actual callbacks. A late tick holds the command instead of
        # skipping waypoints on a narrow vertical approach.
        p0 = self.point
        f0 = self.q[7:].copy()
        for i in range(1, frames + 1):
            u = smooth(i/frames)
            if point is not None:
                self.point = p0 + u*(point-p0)
                self.q[:7] = self.robot.ik(self.point-self.offset, self.R, self.q)
            if hand is not None:
                self.q[7:] = f0 + u*(hand-f0)
            yield self.q.copy(), phase

    def reach(self, high):
        if self.point is None:
            start = self.q.copy()
            end = np.r_[self.robot.ik(high-self.offset,self.R,start), self.pre]
            frames = max(52, int(np.ceil(45*np.max(abs(end[:7]-start[:7])))))
            for i in range(1, frames + 1):
                self.q = start + (end-start)*smooth(i/frames)
                yield self.q.copy(), 'approach'
            self.point = high
        else:
            distance = np.linalg.norm(high - self.point)
            yield from self.move('return', int(36 + 71*distance), high)

    def empty(self, part):
        # Read after the full vertical stroke, with stationary fingers.
        # A lifted bar remains conspicuous above the original crowns even
        # with four ticks of delay. Either sign of a payload protects it.
        # Use the applied command. A rejected or limited close is not load.
        delta = np.asarray(self.o['cmd'])[7:] - np.asarray(self.o['q'])[7:]
        loaded = max(delta[1], (delta[6]+delta[8])*.5) > .003
        p = self.o['clouds'].get(part)
        raised = p is not None and np.count_nonzero(p[:, 2] > .107) >= 12
        return not loaded and not raised

    def run(self):
        self.q = np.array(self.o['q'], dtype=float)
        self.point = None
        while self.o['t'] < .16:
            yield self.q.copy(), 'look'
        order = self.o['order']
        labels = order['parts']
        for cell, dst in jobs(order):
            for attempt in range(2):
                if self.o['t'] > order['limit'] - 10:
                    break
                part, src = localize(cell, self.o['clouds'], labels)
                low = np.r_[src, PINCH]
                high = np.r_[src, HIGH]
                above = np.r_[dst, HIGH]
                drop = np.r_[dst, DROP]
                yield from self.reach(high)
                yield from self.move('descend', 31, low)
                yield from self.move('settle', 8)
                yield from self.move('close', 16, hand=self.touch)
                yield from self.move('grip', 10, hand=self.hold)
                yield from self.move('lift', 34, high)
                if self.empty(part):
                    self.q[7:] = self.o['cmd'][7:]
                    yield from self.move('reopen', 16, hand=self.pre)
                    self.checks.append((part, 'empty'))
                    if localize(cell, self.o['clouds'], labels)[0] is None:
                        break
                    continue
                distance = np.linalg.norm(above-high)
                yield from self.move('carry', int(35 + 92*distance), above)
                yield from self.move('lower', 32, drop)
                yield from self.move('settle', 8)
                yield from self.move('relax', 8, hand=self.touch)
                yield from self.move('open', 11, hand=self.pre)
                yield from self.move('retract', 26, above)
                clouds = self.o['clouds']
                occupied = any(near(clouds[k], dst) for k in labels)
                self.checks.append((part, 'occupied' if occupied else 'unconfirmed'))
                if occupied or part is None or not near(clouds[part], cell):
                    break
        while True:
            yield self.q.copy(), 'done'

    def step(self, o):
        self.o = o
        if self.plan is None:
            self.plan = self.run()
        return next(self.plan)
