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
GRIP_HEIGHT = .050          # z from tray base, clear of the step
PRELOAD = 7.0               # force scale for geometry.planes, not a force reading
FIRST_LIFT = .012           # upper end of the 10-12 mm extraction range
TRANSIT_LIFT = .025
RAMP_START, GATE = .089, .144  # tray centre relative to nominal rack y
HEIGHT_REF = .0117
SEAT_ALLOWANCE = .002       # compliance and creep before release
SLOT_SPAN = .126
EMPTY = np.empty((0, 3))


def blend(u):
    """Quintic blend with zero velocity and acceleration at both ends."""
    return u**3 * (10 + u * (-15 + 6*u))


def lift_trim(order):
    """Trade up to 2 mm of lift for headroom when the goal rails are distant."""
    # Project the two guide boxes onto world y. The leading tray edge extends
    # 42 mm, plus about 3.1 mm at 2 degrees of yaw. Round up for drift.
    yaw = np.deg2rad(order['yaw_deg'])
    extent = .110 * abs(np.sin(yaw)) + .063 * abs(np.cos(yaw))
    entry = order['goal'][1] - order['rack'][1] - extent - .047
    # Preserve the full lift if a rail can be reached before the ramp begins.
    return .002 * blend(np.clip((entry - RAMP_START) / (GATE - RAMP_START), 0., 1.))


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
        if self.phase in ('lift', 'out', 'carry'):
            self.low_count = self.low_count + 1 if self.preload < .006 else 0
            if self.low_count >= 6:
                self.phase = 'stop'
                return self.last, self.phase
        if self.phase in ('close', 'pinch', 'lock', 'tighten', 'check', 'lift', 'out', 'carry'):
            self.correct(o)

        command, phase = next(self.plan, (self.last, 'done'))
        if phase == 'retry':
            self.plan = self.est = self.ref = None
            self.since = o['t']
            phase = 'sense' if self.attempts < 2 else 'stop'
        self.last, self.phase = command, phase
        return command, phase

    def correct(self, o):
        """Use differential lift to estimate pitch even for unequal part heights.

        Filter on the control clock. Each camera sample normally stays for two
        calls. Freeze compensation if either part is occluded or implausible.
        """
        heights = []
        for label in o['order']['payload']:
            cloud = o['clouds'].get(label, EMPTY)
            if len(cloud) < 80:
                return
            heights.append(np.quantile(cloud[:, 2], .96))
        h = np.array(heights)
        if not np.isfinite(h).all():
            return
        if self.phase in ('close', 'pinch', 'lock', 'tighten', 'check'):
            if self.ref is None:
                self.ref = h
            else:
                self.ref += .15 * (h - self.ref)
            return
        if self.ref is None:
            return
        left, right = h - self.ref
        if min(left, right) < .003 or max(left, right) > .035 or abs(left - right) > .010:
            return
        # Rotation about local +y lowers the +x part. Limit speed with delayed vision.
        u = np.clip((right - left) * 6.0 / SLOT_SPAN, -.14, .14)
        self.rate += .27 * (u - self.rate)
        self.pitch_adj = np.clip(self.pitch_adj + self.rate/60, -.14, .14)
        # Common-mode correction is valid only on the lower plateau.
        if self.phase == 'out' and self.rack_offset < RAMP_START - .002:
            vz = np.clip((self.height_ref - (left + right)/2) * 4.5, -.004, .006)
            self.vz += .2 * (vz - self.vz)
            self.heave = np.clip(self.heave + self.vz/60, -.001, .003)

    def motion(self, order, q):
        """Yield one target per callback. A slow callback never skips a waypoint."""
        xy, yaw, width = self.est
        R, offset, pre, touch, per_newton = planes(
            self.r, width, pitch=-.12, distal=1.67, thumb0=1.67, spacing=.008)
        offset = offset - [0., 0., GRIP_HEIGHT]
        grip = touch + PRELOAD * per_newton
        rack_y = order['rack'][1]
        src = np.r_[xy, order['deck_z'], yaw]
        above = src + [0, 0, .085, 0]
        trim = lift_trim(order)
        self.height_ref = HEIGHT_REF - trim
        low = src + [0, 0, FIRST_LIFT - trim, 0]
        gate = src + [0, GATE + rack_y - xy[1], TRANSIT_LIFT, 0]
        dest = np.r_[order['goal'], np.deg2rad(order['yaw_deg'])]
        high = dest.copy()
        high[2] = gate[2]
        seat = dest + [0, 0, SEAT_ALLOWANCE, 0]
        clear = dest + [0, 0, .100, 0]

        def arm(v):
            # Pivot near the opposed pads so levelling does not shift the grasp.
            zrot = rz(v[3])
            rotation = zrot @ ry(self.pitch_adj)
            pos = v[:3] - rotation @ offset
            pos += zrot @ [-GRIP_HEIGHT * self.pitch_adj, 0., self.heave]
            return self.r.ik(pos, rotation @ R, self.last)

        to = np.r_[arm(above), pre]
        for i in range(1, 37):
            yield q + (to - q) * blend(i/36), 'above'
        pose, hand = above, pre

        def move(phase, ticks, target, fingers):
            nonlocal pose, hand
            for i in range(1, ticks+1):
                u = blend(i/ticks)
                v = pose + (target - pose)*u
                if phase == 'out':
                    self.rack_offset = v[1] - rack_y
                    f = (self.rack_offset - RAMP_START) / (GATE - RAMP_START)
                    v[2] = low[2] + (gate[2] - low[2]) * blend(np.clip(f, 0., 1.))
                yield np.r_[arm(v), hand + (fingers - hand)*u], phase
            pose, hand = target, fingers

        yield from move('down', 35, src, pre)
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
        yield from move('out', 80, gate, grip)
        yield from move('carry', 72, high, grip)
        yield from move('seat', 39, seat, grip)
        yield from move('unload', 15, seat, touch)
        yield from move('open', 22, seat, pre)
        yield from move('up', 32, clear, pre)
