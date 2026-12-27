"""J3. Read the rack, clear the socket, install, inspect, optionally trim once.

Only step() receives workcell data. Each generator advances one command per
callback, including when a callback is late. All geometry is in metres.
"""
import numpy as np
from robot import Robot, rz
from geometry import planes
from cap import fit_cap


def ramp(seconds):
    """Cubic blend with zero endpoint velocities at the 60 Hz interface."""
    n = max(1, round(seconds * 60))
    for i in range(1, n+1):
        x = i / n
        yield x*x*(3-2*x)


def above(position, yaw, height=0.):
    return np.array([*position[:2], position[2]+height, yaw])


class UnsafeMove(Exception):
    """Movement would require a new grasp or IK branch outside the tested range."""


class Policy:
    version = 'J3.4'
    # Normal-force command before contact compliance, per opposing side.
    preload = 5.
    # Lift halfway through the nominal 4 mm play. Stop just shy of the lugs' stops.
    float_z = .002
    lock_margin = .030

    def __init__(self):
        self.r = Robot()
        self.plan = None
        self.loaded = False
        self.lost_ticks = 0
        self.pos = None
        self.part = None

    def step(self, o):
        self.obs = o
        if self.plan is None:
            self.q = np.array(o['q'], dtype=float)
            self.order = o['order']
            self.plan = self.work()
        try:
            if self.loaded:
                self.lost_ticks = 0 if self.resisted() else self.lost_ticks+1
                if self.lost_ticks >= 6:
                    raise UnsafeMove('persistent loss of both opposing forces')
            if o['t'] >= self.order['limit']-.05:
                raise UnsafeMove('time limit')
            return next(self.plan, (self.q.copy(), 'done'))
        except UnsafeMove:
            return np.array(o['cmd'], dtype=float), 'stop'

    def arm(self, pos):
        """The virtual tool point is the centre of the bottom of the spindle."""
        a = rz(pos[3])
        target = pos[:3]+[0, 0, self.order['cap_center_height']]-a@self.offset
        rot = a@self.R
        arm = self.r.ik(target, rot, self.q)
        actual, orientation = self.r.fk(arm)
        if np.linalg.norm(actual-target) > .0003 or np.max(abs(rot-orientation)) > .002:
            raise UnsafeMove('unreachable palm pose')
        return arm

    def pause(self, label, seconds=.18):
        for _ in ramp(seconds):
            yield self.q.copy(), label

    def move(self, label, pos, seconds):
        start = self.pos.copy()
        for u in ramp(seconds):
            self.pos = start + u*(pos-start)
            cmd = self.arm(self.pos)
            if max(abs(cmd-self.q[:7])) > .048:
                raise UnsafeMove('discontinuous IK')
            self.q[:7] = cmd
            yield self.q.copy(), label

    def hand(self, label, h, seconds):
        h0 = self.q[7:].copy()
        for u in ramp(seconds):
            self.q[7:] = h0 + u*(h-h0)
            yield self.q.copy(), label

    def resisted(self):
        # Static deflections in rehearsal were about .012 and .008 rad.
        e = np.asarray(self.obs['cmd']) - self.obs['q']
        return e[8] > .0015 and e[13]+e[15] > .0025

    def check_load(self, color, height, tolerance):
        """Check after deceleration. The top may be partly hidden by the fingers."""
        points = self.obs['clouds'][color]
        if not self.resisted():
            raise UnsafeMove('no opposing grip')
        if len(points) >= 120:
            top = np.quantile(points[:, 2], .985)
            if abs(top-self.cap_top-height) > tolerance:
                raise UnsafeMove('cap outside height window')

    def pickup(self, p):
        yield from self.move('lower', p, 1.)
        yield from self.pause('aim')
        for attempt in range(2):
            yield from self.hand('close', self.touch, .45)
            yield from self.hand('grip', self.hold + attempt*self.dq, .25)
            yield from self.pause('settle')
            if self.resisted():
                self.loaded = True
                self.lost_ticks = 0
                return
            yield from self.hand('backoff', self.pre, .4)
        raise UnsafeMove('empty grasp twice')

    def release(self, color):
        yield from self.pause('ready')
        self.check_load(color, self.pos[2], .012)
        self.loaded = False
        yield from self.hand('loosen', self.touch, .18)
        yield from self.hand('open', self.pre, .35)
        yield from self.move('withdraw', self.pos+[0, 0, .110, 0], .95)

    def locate(self, label):
        """Multi-frame estimate while the hand is away from the rack."""
        rack = np.array(self.order['rack'])+[0, 0, self.order['cap_center_height']]
        fits = []
        stamp = -1
        for _ in range(24):
            if self.obs['stamp'] > stamp:
                stamp = self.obs['stamp']
                f = fit_cap(self.obs['clouds'][self.new], self.order['cap_size'], rack)
                if (f is not None and abs(f[2]) < .49 and f[3] < .0016
                        and max(abs(f[:2]-rack[:2])) < .012):
                    fits.append(f[:3])
                    if len(fits) == 3:
                        return np.median(fits, axis=0)
            yield self.q.copy(), label
        if fits:
            return np.median(fits, axis=0)

    def inspect(self):
        """Regrasp only a clearly shifted or underturned upright, seated cap."""
        o = self.order
        center = np.array(o['socket'])+[0, 0, o['cap_center_height']]
        fits = []
        stamp = -1
        for _ in range(8):
            if self.obs['stamp'] > stamp:
                stamp = self.obs['stamp']
                cloud = self.obs['clouds'][self.new]
                fit = fit_cap(cloud, o['cap_size'], center, o['lock'], .3)
                if fit is not None and fit[3] < .0011:
                    dz = np.quantile(cloud[:, 2], .98)-o['socket'][2]-self.cap_top
                    if abs(dz) < .002:
                        fits.append(fit[:3])
                if len(fits) == 3:
                    break
            yield self.q.copy(), 'inspect'
        if len(fits) < 3 or self.obs['t'] > o['limit']-9:
            return
        x, y, yaw = np.median(fits, axis=0)
        offset = np.linalg.norm(center[:2]-[x, y])
        short = o['lock']-yaw
        spread = np.ptp(fits, axis=0)
        if (offset <= .0042 and short <= .145) or max(spread[:2]) > .001 or spread[2] > .025:
            return
        if offset > .007 or short < -.04 or short > .32:
            return
        p = np.array([x, y, o['socket'][2], yaw])
        yield from self.move('recenter', p+[0, 0, .105, 0], .55)
        yield from self.pickup(p)
        yield from self.move('unweight', p+[0, 0, self.float_z, 0], .3)
        yield from self.move('trim', above(o['socket'], o['lock']-self.lock_margin, self.float_z), .8)
        yield from self.release(self.new)

    def work(self):
        o = self.order
        s, tray, rack = (o[k] for k in ('socket', 'recycle', 'rack'))
        a, b = o['entry'], o['lock']
        self.new, self.old = o['primary'], o['old']
        self.cap_top = o['cap_center_height'] + o['cap_size'][2]/2
        w = o['cap_size'][1]
        # Match thumb height to the midpoint of the two opposing pads.
        pitch = np.interp(w, [.036, .040, .044], [-.055, -.085, -.135])
        self.R, self.offset, self.pre, self.touch, self.dq = planes(self.r, w, pitch=pitch)
        self.hold = self.touch + self.preload*self.dq
        self.part = yield from self.locate('observe')

        self.pos = above(s, b, .105)
        q0 = self.q.copy()
        start = np.r_[self.arm(self.pos), self.pre]
        for u in ramp(1.25):
            self.q = q0 + u*(start-q0)
            yield self.q.copy(), 'approach'
        yield from self.pickup(above(s, b))
        yield from self.move('free', above(s, b, self.float_z), .3)
        yield from self.move('unlock', above(s, a, self.float_z), 2.1)
        yield from self.pause('aligned')
        self.check_load(self.old, self.pos[2], .010)
        yield from self.move('lift', above(s, a, .065), .88)
        yield from self.move('to_bin', above(tray, a, .071), 1.85)
        yield from self.move('place', above(tray, a, .006), .85)
        yield from self.release(self.old)

        # Neither the part nor the rack should have moved during disassembly.
        # A fresh second view also supports delayed or initially missing images.
        fresh = yield from self.locate('rescan')
        if self.part is None:
            self.part = fresh
        elif fresh is not None:
            if np.linalg.norm(fresh[:2]-self.part[:2]) < .002 and abs(fresh[2]-self.part[2]) < .04:
                self.part = (self.part+fresh)/2
            else:
                self.part = fresh
        if self.part is None:
            raise UnsafeMove('rack not localized')
        orange = self.obs['clouds'][self.old]
        if len(orange) > 120 and np.linalg.norm(np.median(orange[:, :2], axis=0)-tray[:2]) > .080:
            raise UnsafeMove('old part away from bin')

        x, y, r = self.part
        p = np.array([x, y, rack[2], r])
        yield from self.move('cross', p+[0, 0, .105, 0], 2.6)
        yield from self.pickup(p)
        yield from self.move('pickup', p+[0, 0, .065, 0], .88)
        yield from self.move('carry', above(s, a, .069), 1.95)
        yield from self.pause('center')
        self.check_load(self.new, self.pos[2], .012)
        yield from self.move('insert', above(s, a, self.float_z), 1.)
        yield from self.pause('seated')
        self.check_load(self.new, self.pos[2], .008)
        yield from self.move('lock', above(s, b-self.lock_margin, self.float_z), 2.1)
        yield from self.release(self.new)
        yield from self.inspect()
