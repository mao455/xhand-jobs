"""Autonomous J3. World coordinates in m. Joint and world angles in rad.

Survey -> unlock -> lift -> recycle -> remeasure -> pick -> insert -> lock
-> withdraw -> done. Each move advances one sample per controller callback.
A weak initial grasp can reopen once. Sustained loss or a contradictory
position measurement inhibits the next move and requests a stop.
"""
import numpy as np
from robot import Robot, rz
from geometry import planes
from fitcap import locate

# Nominal preload in the mesh Jacobian model. This is not a force sensor.
PRELOAD = 4.0
PITCH = {36: -.065, 40: -.120, 44: -.155}
FLOAT = .002                # four mm of axial play, use the midpoint
STOP_MARGIN = .065          # leave angular clearance to the mechanical stops
Z = np.array([0., 0., 1.])
HZ = 60


def ramp(seconds, turn=False):
    """Smooth rest-to-rest move, with a constant-speed middle for turns."""
    n = round(HZ * seconds)
    for k in range(1, n + 1):
        f = k / n
        if not turn:
            yield f**3 * (10 + f * (-15 + 6*f))
            continue
        blend = .24
        t = min(f, 1-f)
        if t < blend:
            x = t / blend
            d = blend * (x**3 - .5*x**4)
        else:
            d = t - .5*blend
        d /= 1 - blend
        yield d if f <= .5 else 1 - d


class Policy:
    def __init__(self):
        self.robot = Robot()
        self.program = None
        self.samples = []
        self.issue = None
        self.last_stamp = -1
        self.weak_ticks = 0
        self.watching = False

    def configure(self, order):
        self.order = order
        self.socket = np.array(order['socket'])
        self.bin = np.array(order['recycle'])
        self.entry, self.lock = order['entry'], order['lock']
        self.size = order['cap_size']
        width = self.size[1]
        pitch = PITCH[round(width*1000)]
        self.frame, offset, self.opened, self.touch, self.delta = planes(
            self.robot, width, pitch=pitch)
        self.rel = offset - Z*order['cap_center_height']
        self.hold = self.touch + PRELOAD*self.delta
        self.load_axis = self.delta / (self.delta @ self.delta)

    def scan(self):
        """Only called while the hand is out of the rack camera views."""
        if self.obs['stamp'] <= self.last_stamp:
            return
        self.last_stamp = self.obs['stamp']
        estimate = locate(self.obs['clouds']['cyan'], self.size, self.order['rack'])
        if estimate is not None:
            p, yaw = estimate
            self.samples.append([*p, yaw])

    def pick_pose(self):
        est = np.median(self.samples, axis=0)
        return est[:3], est[3]

    def joints(self):
        # p denotes the intended centre of the square core's bottom face.
        yaw = rz(self.a)
        self.arm = self.robot.ik(self.p - yaw @ self.rel, yaw @ self.frame, self.arm)
        return np.concatenate((self.arm, self.hand))

    def move(self, phase, seconds, pos=None, angle=None, hand=None, turn=False):
        p, a, h = self.p, self.a, self.hand
        for f in ramp(seconds, turn):
            if pos is not None:
                self.p = p + (pos-p)*f
            if angle is not None:
                self.a = a + (angle-a)*f
            if hand is not None:
                self.hand = h + (hand-h)*f
            yield self.joints(), self.prefix + phase

    def load(self):
        return float((self.hold-self.obs['q'][7:]) @ self.load_axis)

    def verify(self, name, color, delay):
        """Check a stationary waypoint using delayed clouds.

        Absence due to occlusion is inconclusive. Reject clear evidence of a
        cartridge elsewhere, requiring multiple independent acquisitions.
        """
        seen = -1
        bad = 0
        for k, command in enumerate(self.move(name, delay)):
            o = self.obs
            if k >= 6 and o['stamp'] > seen:
                seen = o['stamp']
                cloud = o['clouds'][color]
                if len(cloud) > 100:
                    local = cloud - self.p
                    near = (np.sum(local[:, :2]**2, axis=1) < .052**2)
                    if np.count_nonzero(near & (local[:, 2] > .062)
                                        & (local[:, 2] < .114)) < 12:
                        bad += 1
            yield command
        if bad >= 3:
            self.issue = color + ' not at ' + name

    def grasp(self, src, angle):
        yield from self.move('hover', .90, src + .025*Z, angle)
        yield from self.move('descend', .55, src)
        yield from self.move('align', .15)
        for attempt in range(2):
            yield from self.move('close', .55, hand=self.touch)
            yield from self.move('squeeze', .28, hand=self.hold)
            yield from self.move('grasp', .15)
            if self.load() >= .8:
                self.watching = True
                self.weak_ticks = 0
                return
            if not attempt:
                yield from self.move('reopen', .48, hand=self.opened)
                # A false start can displace the upright part. Reacquire
                # the spare with the hand clear before repeating closure.
                if self.prefix == 'new-':
                    yield from self.move('backoff', .95, src + .115*Z)
                    yield from self.rescan()
                    src, angle = self.pick_pose()
                    yield from self.move('realign', .6, src + .115*Z, angle)
                    yield from self.move('return', 1., src)
        self.issue = 'insufficient grasp deflection'

    def rescan(self):
        previous = self.samples
        self.samples = []
        for k, command in enumerate(self.move('survey', .35)):
            if k >= 6:
                self.scan()
            yield command
        if len(self.samples) < 4:
            self.samples = previous

    def exchange(self, old):
        self.prefix = 'old-' if old else 'new-'
        color = 'orange' if old else 'cyan'
        if old:
            src, angle, dest = self.socket, self.lock, self.bin
        else:
            yield from self.rescan()
            src, angle = self.pick_pose()
            dest = self.socket
            yield from self.move('approach', 2., src + .135*Z, angle)

        yield from self.grasp(src, angle)
        if self.issue:
            return
        src = self.p
        if old:
            yield from self.move('unload', .36, src + FLOAT*Z)
            yield from self.move('unlock', 3., angle=self.entry, turn=True)
            yield from self.verify('clear', color, .24)
        yield from self.move('lift', 1.05, src + .069*Z)
        yield from self.verify('check-lift', color, .24)
        yield from self.move('transfer', 1.9, dest + .069*Z, self.entry)
        yield from self.move('lower', .85, dest + .013*Z)
        yield from self.move('seat', .55, dest + (.001 if old else FLOAT)*Z)
        if not old:
            yield from self.verify('insert', color, .24)
            yield from self.move('lock', 3., angle=self.lock-STOP_MARGIN, turn=True)
            yield from self.move('settle', .38, dest + .0004*Z)
        yield from self.verify('pause', color, .24)
        self.watching = False
        yield from self.move('relax', .26, hand=self.touch)
        yield from self.move('open', .48, hand=self.opened)
        yield from self.move('withdraw', 1.15, dest + .135*Z)

    def motion(self):
        start = self.obs['q'].copy()
        self.arm = start[:7]
        self.p = self.socket + .135*Z
        self.a, self.hand = self.lock, self.opened
        first = self.joints()
        for f in ramp(1.65):
            yield start + f*(first-start), 'approach'
        self.prefix = 'old-'
        yield from self.move('above', .2)
        yield from self.exchange(True)
        if not self.issue:
            yield from self.exchange(False)
        final = self.joints()
        while True:
            yield final.copy(), 'done'

    def step(self, o):
        self.obs = o
        if self.program is None:
            if not hasattr(self, 'order'):
                self.configure(o['order'])
            self.scan()
            if len(self.samples) < 5:
                return o['cmd'], 'survey' if o['t'] < 2. else 'stop'
            self.program = self.motion()
        if self.watching:
            self.weak_ticks = self.weak_ticks+1 if self.load() < .65 else 0
            if self.weak_ticks >= 5:
                self.issue = 'grip lost'
        if not self.issue:
            goal, phase = next(self.program)
            # An unreachable target or loss of tracking must not be chased
            # by a discontinuous command.
            jump = abs(goal-o['cmd'])
            if (not np.isfinite(goal).all() or jump[:7].max() > .05
                    or jump[7:].max() > 5/60):
                self.issue = 'invalid joint step'
        if self.issue:
            return o['cmd'], 'stop'
        return goal, phase
