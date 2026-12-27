"""J4 single-order controller. Only public observations and the empty robot model.

sense -> above -> down -> wait -> close -> pinch -> lock [-> tighten, check]
      -> lift -> out -> carry -> seat -> unload -> open -> up -> done.
If the hand closes on air, reopen above the shelf and reacquire once.
A sustained loss of preload in transit or an unavailable initial pose ends in stop.
"""
import numpy as np

from geometry import planes
from robot import Robot, ry, rz


WIDTHS = np.array([35, 36, 38, 40, 41]) * .001
GRIP_HEIGHT = .045          # z from tray base, clear of the step
PRELOAD = 8.5               # force scale for geometry.planes, not a force reading
FIRST_LIFT = .0108         # 5.2 mm static headroom for the tallest part
EXTRA_LIFT = .021
LEVEL_END, GATE = .083, .148  # tray centre relative to nominal rack y
HEIGHT_REF = .0114
SEAT_ALLOWANCE = .0013       # compliance and creep before release
SLOT_SPAN = .126
RIM_SPAN = .154             # approximate separation of the two sampled bands
CLOSING = ('close', 'pinch', 'lock', 'tighten', 'check')
MOVING = ('lift', 'out', 'carry')
EMPTY = np.empty((0, 3))


def blend(u):
    """Quintic blend with zero velocity and acceleration at both ends."""
    return u**3 * (10 + u * (-15 + 6*u))


def locate(points, order):
    """Four-sided fit to just the upright part of the coloured handle."""
    rack = np.asarray(order['rack'])
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    z = points[:, 2] - order['deck_z']
    xy = points[(z > .026) & (z < .068), :2]
    xy = xy[np.all(np.abs(xy - rack) < [.039, .033], axis=1)]
    if len(xy) < 100:
        return None

    angle = 0.
    for cut in (.0035, .002, .0018, .0018):
        rotation = rz(angle)[:2, :2]
        x, y = (xy @ rotation).T
        xm, xp = np.quantile(x, [.03, .97])
        ym, yp = np.quantile(y, [.03, .97])
        errors = np.array([x - xm, x - xp, y - ym, y - yp])
        side = np.argmin(np.abs(errors), axis=0)
        faces = []
        xx = xy_sum = 0.
        for i, error in enumerate(errors):
            use = (side == i) & (np.abs(error) < cut)
            if np.count_nonzero(use) < 15:
                return None
            faces.append(np.median((x if i < 2 else y)[use]))
            if i >= 2:
                # Pool slopes of the two longer faces, allowing separate intercepts.
                u = x[use] - x[use].mean()
                xx += u @ u
                xy_sum += u @ error[use]
        xm, xp, ym, yp = faces
        center = rotation @ np.array([(xm + xp)/2, (ym + yp)/2])
        angle = np.clip(angle + xy_sum / (xx + 1e-8), -.036, .036)

    if (abs(xp - xm - .054) > .010 or abs(yp - ym - .038) > .006
            or np.max(np.abs(center - rack)) > .008):
        return None
    width = WIDTHS[np.argmin(np.abs(WIDTHS - (yp - ym)))]
    return center, angle, width


class Policy:
    def __init__(self):
        self.r = Robot()
        self.attempts = 0
        self.phase = 'sense'
        self.plan = None
        self.est = None
        self.last = None
        self.ref = None
        self.pitch_adj = self.heave = self.rate = self.vz = 0.
        self.heading = self.rack_offset = 0.
        self.rim0 = None
        self.drift = 0.
        self.lifts = []
        self.low_count = 0
        self.preload = 0.
        self.since = 0.

    def step(self, o):
        if self.phase in ('done', 'stop'):
            return self.last, self.phase
        order = o['order']
        if self.plan is None:
            self.last = np.asarray(o['cmd']).copy()
            self.est = locate(o['target'], order)
            if self.est is None:
                if o['t'] - self.since >= 2.:
                    self.phase = 'stop'
                return self.last, self.phase
            self.attempts += 1
            self.plan = self.motion(order, np.asarray(o['q']).copy())

        # Near-static servo deflection is a proxy for pinch load, not a sensor.
        error = np.asarray(o['cmd']) - o['q']
        self.preload = error[8] + .75 * (error[13] + error[15])
        if self.phase in MOVING:
            self.low_count = self.low_count + 1 if self.preload < .006 else 0
            if self.low_count >= 6:
                self.phase = 'stop'
                return self.last, self.phase
        if self.phase in CLOSING or self.phase in MOVING:
            self.correct(o)

        command, phase = next(self.plan, (self.last, 'done'))
        if phase == 'retry':
            self.plan = self.est = self.ref = self.rim0 = None
            self.since = o['t']
            phase = 'sense' if self.attempts < 2 else 'stop'
        self.last, self.phase = command, phase
        return command, phase

    def rim_heights(self, o):
        # Project on the current long axis. Using the handle median avoids
        # needing synchronous FK for camera frames that are four ticks old.
        # The inner exclusion removes the coloured pedestal on stepped trays.
        tray = o['clouds'].get(o['order']['tray'], EMPTY)
        handle = o['target']
        if len(tray) <= 150 or len(handle) <= 100:
            return None
        axis = np.array([np.cos(self.heading), np.sin(self.heading)])
        x = tray[:, :2] @ axis - np.median(handle[:, :2] @ axis)
        ends = (tray[x < -.054, 2], tray[x > .054, 2])
        if min(map(len, ends)) < 55:
            return None
        z = np.array([np.quantile(e, .963) for e in ends])
        return z if np.isfinite(z).all() else None

    @staticmethod
    def part_heights(o):
        z = []
        for label in o['order']['payload']:
            cloud = o['clouds'].get(label, EMPTY)
            if len(cloud) < 60:
                return None
            z.append(np.quantile(cloud[:, 2], .96))
        z = np.array(z)
        return z if np.isfinite(z).all() else None

    def correct(self, o):
        """Regulate pitch and early lift on the control clock.

        Track each side relative to itself at rest. Prefer the rigid rim to
        the loose parts, whose top surfaces can vanish under the lintels.
        Keep independent references so switching does not mix their heights.
        """
        rim = self.rim_heights(o)
        if self.phase in CLOSING:
            h = self.part_heights(o)
            if rim is not None:
                self.rim0 = rim if self.rim0 is None else .85*self.rim0 + .15*rim
            if h is not None:
                if self.ref is None:
                    self.ref = h
                else:
                    self.ref += .15 * (h - self.ref)
            return

        on_rim = rim is not None and self.rim0 is not None
        if on_rim:
            left, right = rim - self.rim0
            scale = RIM_SPAN
        else:
            h = self.part_heights(o)
            if self.ref is None or h is None:
                return
            left, right = h - self.ref
            scale = SLOT_SPAN
        if (max(left, right) < .003 or min(left, right) < -.003
                or max(left, right) > .045 or abs(left - right) > .023):
            return
        # Rotation about local +y lowers the +x part. Limit speed with delayed vision.
        if self.phase == 'carry' and on_rim:
            self.lifts.append(.5*(left + right))
        # Integrate a rate bias to oppose persistent slip under the rack.
        # Decay it after extraction to avoid winding up during the turn.
        err = (right - left) / scale
        if self.phase == 'out' and self.rack_offset < .103:
            self.drift = np.clip(self.drift + .23*err, -.30, .30)
        else:
            self.drift *= .80
        u = np.clip(6.9*err + self.drift, -.52, .52)
        self.rate += .5 * (u - self.rate)
        self.pitch_adj = np.clip(self.pitch_adj + self.rate/60, -.34, .34)
        # Common-mode correction is valid only on the lower plateau.
        if self.phase == 'out' and self.rack_offset < LEVEL_END:
            vz = np.clip((HEIGHT_REF - (left + right)/2) * 6.8, -.009, .018)
            self.vz += .38 * (vz - self.vz)
            self.heave = np.clip(self.heave + self.vz/60, -.001, .011)

    def motion(self, order, q):
        """Yield one target per callback. A slow callback never skips a waypoint."""
        xy, yaw, width = self.est
        R, offset, pre, touch, per_newton = planes(
            self.r, width, pitch=-.074 - 5.5*(width-.035),
            distal=1.67, thumb0=1.67, spacing=.008)
        grip = touch + PRELOAD * per_newton
        rack_y = order['rack'][1]
        src = np.r_[xy, order['deck_z'], yaw]
        above = src + [0, 0, .085, 0]
        low = src + [0, 0, FIRST_LIFT, 0]
        gate = low + [0, GATE + rack_y - xy[1], EXTRA_LIFT, 0]
        dest = np.r_[order['goal'], np.deg2rad(order['yaw_deg'])]
        high = dest.copy()
        high[2] = gate[2]
        seat = dest + [0, 0, SEAT_ALLOWANCE, 0]
        clear = dest + [0, 0, .100, 0]

        def arm(v):
            # Pivot near the opposed pads so levelling does not shift the grasp.
            self.heading = v[3]
            zrot = rz(v[3])
            rotation = zrot @ ry(self.pitch_adj)
            pos = v[:3] - rotation @ offset
            pos[2] += GRIP_HEIGHT + self.heave
            return self.r.ik(pos, rotation @ R, self.last)

        to = np.r_[arm(above), pre]
        for i in range(1, 49):
            yield q + (to - q) * blend(i/48), 'above'
        pose, hand = above, pre

        def move(phase, ticks, target, fingers):
            nonlocal pose, hand
            for i in range(1, ticks+1):
                u = blend(i/ticks)
                v = pose + (target - pose)*u
                if phase == 'out':
                    self.rack_offset = v[1] - rack_y
                    # Start the second rise near 83 mm. Give z its own
                    # smooth time law while the tray is still moving forward.
                    f = (i/ticks - .535)/.42
                    v[2] = low[2] + EXTRA_LIFT * blend(np.clip(f, 0., 1.))
                yield np.r_[arm(v), hand + (fingers - hand)*u], phase
            pose, hand = target, fingers

        yield from move('down', 43, src, pre)
        yield from move('wait', 8, src, pre)
        yield from move('close', 20, src, touch)
        yield from move('pinch', 12, src, grip)
        yield from move('lock', 6, src, grip)
        if self.preload < .024:
            grip = touch + (PRELOAD + 3.) * per_newton
            yield from move('tighten', 12, src, grip)
            yield from move('check', 6, src, grip)
        if self.preload < .012:
            yield from move('reset', 30, src, pre)
            yield from move('back', 44, above, pre)
            yield self.last, 'retry'
            return

        yield from move('lift', 24, low, grip)
        yield from move('out', 68, gate, grip)
        yield from move('carry', 62, high, grip)
        # At the end of the upper plateau the nominal tray height is
        # constant. Adjust the descent for residual sag, with bounded travel.
        if len(self.lifts) >= 8:
            residual = FIRST_LIFT+EXTRA_LIFT - np.median(self.lifts[-8:])
            seat[2] += np.clip(residual, -.003, .009)
        yield from move('seat', 39, seat, grip)
        yield from move('unload', 15, seat, touch)
        yield from move('open', 22, seat, pre)
        yield from move('up', 44, clear, pre)
