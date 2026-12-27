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
    version = 'J3R.8'
    # Normal-force command before contact compliance, per opposing side.
    preload = 5.5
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
        self.sag = 0.
        self.prev = None
        # Linear servos following a ramp lag by kd/kp, plus half a sample
        # when reading q immediately after a command change. Prior weight
        # equivalent to 12 samples at 0.1 rad/s.
        self.vv = np.full(7, .12)
        self.ev = self.vv * (1/120 + np.array([92.,110.,70.,60.,18.,18.,11.]) /
                             [2600.,3000.,2100.,2000.,700.,700.,500.])

    def track(self, o):
        cmd = np.asarray(o['cmd'])[:7]
        if self.prev is not None and abs(o['t']-self.last_t-1/60) < .001:
            v = (cmd - self.prev)*60
            self.ev += v*(cmd - np.asarray(o['q'])[:7])
            self.vv += v*v
        self.prev = cmd.copy()
        self.last_t = o['t']

    def step(self, o):
        self.obs = o
        self.track(o)
        if self.plan is None:
            self.q = np.array(o['q'], dtype=float)
            self.order = o['order']
            self.plan = self.work()
        try:
            if self.loaded:
                self.lost_ticks = 0 if self.resisted() else self.lost_ticks+1
                if self.lost_ticks >= 6:
                    raise UnsafeMove('persistent loss of opposing grip')
            if o['t'] >= self.order['limit']-.05:
                raise UnsafeMove('time limit')
            return next(self.plan, (self.q.copy(), 'done'))
        except UnsafeMove as exc:
            self.reason = str(exc)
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
        # Equalize joint lags for a rotation about the remote spindle axis.
        # A common delay preserves the path. Differential delay lifts one ear.
        turning = label in ('unlock', 'lock', 'trim')
        lead = np.clip(self.ev/self.vv - .039, -.017, .020)
        nominal = self.q[:7].copy()
        for u in ramp(seconds):
            self.pos = start + u*(pos-start)
            ideal = self.arm(self.pos)
            cmd = ideal
            if turning and u < 1:
                cmd = ideal + lead*60*(ideal-nominal)
            nominal = ideal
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

    def reserve(self):
        # Equivalent static preload at the weakest side. A consistency
        # estimate using nominal joint stiffness, not a force measurement.
        e = np.asarray(self.obs['cmd']) - self.obs['q']
        return min(e[8]/self.dq[1], (e[13]+e[15])/(self.dq[6]+self.dq[8]))

    def top(self, color, height):
        points = self.obs['clouds'][color]
        if len(points) < 120:
            return None
        low, high = np.quantile(points[:,2], [.015, .985])
        err = high - self.cap_top - height
        # A low upper edge of a short visible strip may just be occlusion.
        if err < 0 and high-low < self.order['cap_size'][2]-.008:
            return None
        return err

    def check_load(self, color, height, tolerance):
        """Check after deceleration. The top may be partly hidden by the fingers."""
        if not self.resisted():
            raise UnsafeMove('no opposing grip')
        err = self.top(color, height)
        if err is not None and abs(err) > tolerance:
            raise UnsafeMove('cap outside height window')

    def pickup(self, p):
        yield from self.move('lower', p, .72)
        yield from self.pause('aim')
        for attempt in range(2):
            yield from self.hand('close', self.touch, .36)
            yield from self.hand('grip', self.hold + 2*attempt*self.dq, .22)
            yield from self.pause('settle')
            reserve = self.reserve()
            if reserve < 2.6:
                extra = np.clip(4.6-reserve, 0., 3.5-2*attempt)
                yield from self.hand('squeeze', self.q[7:] + extra*self.dq, .16)
                yield from self.pause('settle', .14)
            if self.resisted() and self.reserve() >= 1.3:
                self.loaded = True
                self.lost_ticks = 0
                return
            yield from self.hand('backoff', self.pre, .4)
        raise UnsafeMove('empty grasp twice')

    def release(self, color, inspect=False):
        yield from self.pause('ready')
        self.check_load(color, self.pos[2] - self.sag, .012)
        self.loaded = False
        self.sag = 0.
        yield from self.hand('loosen', self.touch, .18)
        yield from self.hand('open', self.pre, .35)
        if inspect:
            # Keep the open fingers nearby until the regrasp decision. Once
            # fully clear, never re-enter during the automatic tension test.
            yield from self.move('withdraw', above(self.order['socket'], self.pos[3], .060), .48)
            yield from self.inspect()
        else:
            yield from self.move('withdraw', self.pos+[0, 0, .110, 0], .72)

    def locate(self, label):
        """Multi-frame estimate while the hand is away from the rack."""
        rack = np.array(self.order['rack'])+[0, 0, self.order['cap_center_height']]
        fits = []
        edge = []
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
                elif (label == 'rescan' and self.part is None and f is not None
                      and abs(f[2]) < .49 and f[3] < .0013
                      and max(abs(f[:2]-rack[:2])) <= .014):
                    # The part was loaded within 10 mm of the rack centre.
                    # Keep an outlying reading only for the last-resort check.
                    points = self.obs['clouds'][self.new]
                    top = np.quantile(points[:,2], .98)
                    if abs(top-self.cap_top-self.order['rack'][2]) < .003:
                        edge.append(f[:3])
            yield self.q.copy(), label
        if fits:
            return np.median(fits, axis=0)
        if len(edge) >= 5:
            mid = np.median(edge, axis=0)
            close = np.all(abs(edge-mid) < [.0008, .0008, .014], axis=1)
            if close.sum() >= max(5, .75*len(edge)):
                mid[:2] = np.clip(mid[:2], rack[:2]-.010, rack[:2]+.010)
                mid[2] = np.clip(mid[2], -np.deg2rad(26), np.deg2rad(26))
                yield from self.pause('rack_bound', .05)
                return mid

    def inspection_pose(self):
        """Find three mutually consistent fits after partial withdrawal."""
        o = self.order
        center = np.array(o['socket'])+[0, 0, o['cap_center_height']]
        fits = []
        # Discard images acquired while the hand was still crossing the cap.
        stamp = self.obs['t'] - .001
        for _ in range(20):
            if self.obs['stamp'] > stamp:
                stamp = self.obs['stamp']
                cloud = self.obs['clouds'][self.new]
                fit = fit_cap(cloud, o['cap_size'], center, o['lock'], .3)
                if fit is not None and fit[3] < .0011:
                    dz = np.quantile(cloud[:, 2], .98)-o['socket'][2]-self.cap_top
                    if abs(dz) < .002:
                        fits.append(fit[:3])
                        if len(fits) >= 3:
                            recent = np.array(fits[-5:])
                            mid = np.median(recent, axis=0)
                            good = np.all(abs(recent-mid) < [.00085,.00085,.014], axis=1)
                            if good.sum() >= 3:
                                return np.median(recent[good], axis=0)
            yield self.q.copy(), 'inspect'

    def inspect(self):
        """Regrasp only a clearly shifted or underturned upright, seated cap."""
        o = self.order
        fit = yield from self.inspection_pose()
        trim = False
        if fit is not None and self.obs['t'] < o['limit']-9:
            x, y, yaw = fit
            offset = np.linalg.norm(fit[:2]-o['socket'][:2])
            short = o['lock']-yaw
            trim = ((offset > .004 or short > .12) and offset <= .008
                    and -.04 <= short <= .38)
        if not trim:
            yield from self.move('clear', self.pos+[0, 0, .055, 0], .46)
            return
        p = np.array([x, y, o['socket'][2], yaw])
        yield from self.move('recenter', p+[0, 0, .060, 0], .48)
        yield from self.pickup(p)
        yield from self.move('unweight', p+[0, 0, self.float_z, 0], .3)
        yield from self.move('trim', above(o['socket'], o['lock']-self.lock_margin, self.float_z), .8)
        yield from self.release(self.new)

    def measure_sag(self, color, label):
        """Stop above the destination and correct only consistent downward slip."""
        yield from self.pause(label, .16)
        stamp = -1
        lag = []
        for _ in range(6):
            if self.obs['stamp'] > stamp:
                stamp = self.obs['stamp']
                err = self.top(color, self.pos[2])
                if err is not None:
                    lag.append(-err)
            yield self.q.copy(), label
        self.sag = 0.
        if len(lag) >= 2 and np.ptp(lag) < .003:
            deficit = float(np.median(lag))
            if .002 < deficit < .016:
                self.sag = deficit
        self.check_load(color, self.pos[2]-self.sag, .009)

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
        self.offset[2] += .003  # buy 3 mm of extra vertical pad travel
        self.hold = self.touch + self.preload*self.dq
        self.part = yield from self.locate('observe')

        self.pos = above(s, b, .105)
        q0 = self.q.copy()
        start = np.r_[self.arm(self.pos), self.pre]
        for u in ramp(.94):
            self.q = q0 + u*(start-q0)
            yield self.q.copy(), 'approach'
        yield from self.pickup(above(s, b))
        yield from self.move('free', above(s, b, self.float_z), .3)
        yield from self.move('unlock', above(s, a, self.float_z), 1.54)
        yield from self.pause('aligned')
        self.check_load(self.old, self.pos[2], .010)
        yield from self.move('lift', above(s, a, .065), .60)
        yield from self.move('to_bin', above(tray, a, .071), 1.10)
        yield from self.measure_sag(self.old, 'bin_check')
        yield from self.move('place', above(tray, a, .005+self.sag), .65)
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
        yield from self.move('cross', p+[0, 0, .105, 0], 1.80)
        yield from self.pickup(p)
        yield from self.move('pickup', p+[0, 0, .065, 0], .60)
        yield from self.move('carry', above(s, a, .069), 1.15)
        yield from self.measure_sag(self.new, 'center')
        z = self.float_z + self.sag
        yield from self.move('insert', above(s, a, z), .74)
        yield from self.pause('seated')
        self.check_load(self.new, s[2]+self.float_z, .007)
        yield from self.move('lock', above(s, b-self.lock_margin, z), 1.54)
        yield from self.release(self.new, inspect=True)
