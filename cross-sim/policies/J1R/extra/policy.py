"""J1 | top pinch with visual placement correction | SI units, 60 Hz.

The caller supplies all observations. The only persistent registration is the
first rack measurement in this chain, plus a bounded correction from releases.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from robot import Robot, rz
from geometry import planes


def measure(points, rack):
    """Centre xy, thickness, height, yaw, centre-of-mass offset of the middle book."""
    p = np.asarray(points, dtype=float)
    x, y = rack
    p = p[(abs(p[:, 0]-x) < .072) & (abs(p[:, 1]-y) < .050)
          & (p[:, 2] > .094) & (p[:, 2] < .165)]
    if len(p) < 200:
        return None
    top = np.percentile(p[:, 2], 94)
    cap = p[abs(p[:, 2]-top) < .0016, 2]
    if len(cap) < 30:
        return None
    top = np.median(cap)
    side = p[p[:, 2] < top-.002, :2]
    if len(side) < 150:
        return None
    # Fit the two broad faces jointly, rejecting points on end faces.
    xy = side-np.array([x, y])
    yaw = 0.
    for i in range(4):
        uv = xy @ rz(yaw)[:2, :2]
        lo, hi = np.percentile(uv, (6, 94), axis=0)
        sign = np.sign(uv[:, 1]-(lo[1]+hi[1])/2)
        mid = (uv[:, 0] > lo[0]+.004) & (uv[:, 0] < hi[0]-.004)
        if i:
            mid &= abs(uv[:, 1]-cy-sign*half) < .0025
        if mid.sum() < 80:
            return None
        if min((sign[mid] > 0).sum(), (sign[mid] < 0).sum()) < 25:
            return None
        A = np.column_stack([np.ones(mid.sum()), sign[mid], uv[mid, 0]])
        cy, half, a = np.linalg.lstsq(A, uv[mid, 1], rcond=None)[0]
        yaw += np.arctan(a)
    uv = xy @ rz(yaw)[:2, :2]
    ends = uv[abs(uv[:, 1]-cy) < half-.003, 0]
    if len(ends) < 50:
        return None
    lo, hi = np.percentile(ends, [10, 90])
    if not .066 < hi-lo < .094:
        return None
    front = ends[abs(ends-lo) < .002]
    back = ends[abs(ends-hi) < .002]
    if min(len(front), len(back)) < 12:
        return None
    cx = (np.median(front) + np.median(back))/2
    c = np.array(rack) + rz(yaw)[:2,:2] @ [cx, cy]
    if not (.016 < half < .022 and .144 < top < .161 and abs(yaw) < .24
            and np.linalg.norm(c-rack) < .022):
        return None
    # Lower spine is never used to define the box centre. When visible,
    # counter its eccentric mass by moving the pinch towards the spine.
    p = np.asarray(points, dtype=float)
    lower = p[(p[:, 2] > .037) & (p[:, 2] < .080), :2]
    xu = (lower-c) @ rz(yaw)[:2, 0]
    length = hi-lo
    ridge = np.count_nonzero((xu < -length/2-.0016) & (xu > -length/2-.005)) > 25
    dx = -(length/2+.0015)*.005/.162 if ridge else 0.
    return c, 2*half, top, yaw, dx


def blend(x):
    return x*x*x*(10+x*(-15+x*6))


def bottom(points, station, height):
    """Robust lower rim estimate in free space. Return None under occlusion."""
    p = np.asarray(points)
    if len(p) < 300:
        return None
    x, y = station
    z = p[(abs(p[:, 0]-x) < .075) & (abs(p[:, 1]-y) < .055), 2]
    if len(z) < 300:
        return None
    lo, hi = np.percentile(z, [.4, 99.6])
    if not height-.012 < hi-lo < height+.014:
        return None
    return lo-.00055


def held_pose(points, station, width, height, z):
    """Fit opposing end/cover planes at mid-height with a free tilt term.
    Ignore the lower spine in the end fit. Zero correction on weak support.
    """
    if z is None:
        return np.zeros(2), np.zeros(3)
    p = np.asarray(points) - [*station, z]
    x, y, h = p.T
    inside = (h > .004) & (h < .122)
    ends = inside & (abs(y) < width/2-.006) & ((h < .019) | (h > .098))
    faces = inside & (abs(x) < .025)
    shift = np.zeros(2)
    tilt = np.zeros(3)
    for i, mask, low, high in [(0, ends, .033, .047), (1, faces, .015, .023)]:
        u, v = p[mask, i], h[mask] - height/2
        side = p[mask, 1-i]
        sign = np.sign(u)
        if min((u > 0).sum(), (u < 0).sum()) < 24:
            continue
        A = np.column_stack((np.ones_like(u), sign, v, side))
        fit = np.linalg.lstsq(A, u, rcond=None)[0]
        good = abs(u-A@fit) < .0025
        if good.mean() < .8 or min((u[good] > 0).sum(), (u[good] < 0).sum()) < 15:
            continue
        center, radius, slope, skew = np.linalg.lstsq(A[good], u[good], rcond=None)[0]
        if low < radius < high and abs(center) < .008 and abs(slope) < .1:
            shift[i] = center
            if i == 1:
                tilt[0] = -slope
                tilt[2] = skew
            elif np.ptp(v[good]) > .070:
                tilt[1] = slope
    return shift, tilt


class Policy:
    """Observe -> grasp -> lift -> send -> scan -> bring -> lower -> clear.
    Check grip before leaving rack. Retry a read at a lower height. A missed
    lift or scan allows one new pickup. Each order starts with a new fit.
    """
    chain_memory = True
    force = 7.2                     # estimated opposing preload in N
    lift = .116                     # nominal bottom height during transfer
    hover = .111                    # leave room to remeasure on the next order

    def __init__(self):
        self.r = Robot()
        self.cycle = self.anchor = None
        self.trim = np.zeros(2)
        self.placed = False

    def pose(self, point, fingers):
        x, y, dz, angle = point
        rot = rz(angle)
        wrist = np.array([x, y, self.z+dz]) - rot @ self.offset
        if self.align is not None:
            # Keep the pivot at the observed box centre. Fade in the rotation
            # while well above the rack and preserve it through finger release.
            pivot, delta, rotation, z0 = self.align
            phase, ticks, _ = self.path[0]
            gain = blend(min(1., self.k/(.55*ticks))) if phase == 'replace' else 1.
            correction = Rotation.from_rotvec(rotation*gain).as_matrix()
            center = pivot + [0, 0, dz-z0]
            wrist = center + delta*gain + correction @ (wrist-center)
            rot = correction @ rot
        self.arm = self.r.ik(wrist, rot @ self.R, self.arm)
        return np.r_[self.arm, fingers]

    def go(self, name, ticks, target=None):
        self.path.append((name, ticks, target))

    def move(self, name, ticks, a, b, fingers):
        # Cartesian knots are (x, y, bottom clearance before sag, yaw).
        first = np.array(a)
        delta = np.array(b) - first
        self.go(name, ticks, lambda u: self.pose(first+u*delta, fingers))

    def hand(self, name, ticks, fingers):
        self.go(name, ticks, lambda u: np.r_[self.arm, (1-u)*self.start[7:]+u*fingers])

    def plan(self, q, order, info):
        c, w, h, angle, bias = info
        if self.anchor is None:
            self.anchor = c.copy()
        elif self.placed and self.retry == 0:
            # Estimate repeatable release bias using the observed previous
            # placement. Keep the original rack position as the fixed datum.
            residual = c - self.anchor
            if np.max(abs(residual)) < .005:
                self.trim = np.clip(self.trim + .65*residual, -.0025, .0025)
        self.placed = False
        self.size = info
        self.align = None
        self.station = np.array(order['station'])
        pitch = np.clip(-.058 - 8.5*(w-.034), -.123, -.055)
        self.R, off, self.pre, contact, self.dq = planes(
            self.r, w, spacing=.006, pitch=pitch)
        self.offset = off - [bias, 0., 0.]
        self.grip = contact + (self.force + .9*self.retry)*self.dq
        self.contact = contact
        self.z = h - .0305
        self.arm = q[:7].copy()
        above = [*c, self.hover, angle]
        grasp = [*c, 0., angle]
        self.high = [*c, self.lift, angle]
        self.k = 0
        self.start = self.last = q.copy()
        self.path = []
        ready = self.pose(above, self.pre)
        # Peak derivative of the quintic is 1.875. Rate reserve on all axes.
        rates = np.repeat([2.4, 4.1], [7, 12])
        ticks = max(5, int(np.ceil(60*1.875*np.max(abs(ready-q)/rates))))
        self.go('approach', ticks, ready)
        self.move('lower', 23, above, grasp, self.pre)
        self.go('settle', 5)
        self.hand('close', 11, contact)
        self.hand('grip', 9, self.grip)
        self.go('load', 4)
        self.move('lift', 31, grasp, self.high, self.grip)
        # Maintain a comparable acceleration on short and long traversals.
        length = np.linalg.norm(self.station-c)
        self.cross = int(np.ceil(50*np.sqrt(length/.23))) + self.retry*8

    def squeeze(self, o):
        # Project tracking error onto the closing direction, in equivalent N.
        return (self.grip-np.asarray(o['q'])[7:]) @ self.dq / (self.dq @ self.dq)

    def empty_above_rack(self, o, z):
        # Do not close in on a stationary book after a failed pickup, even
        # if a stalled finger has produced a large tracking error.
        if z is not None and z > .050:
            return False
        p = o['target']
        on_table = (len(p) >= 300 and np.percentile(p[:, 2], 98) < .170
                    and np.percentile(p[:, 2], 10) < .090)
        return on_table or self.squeeze(o) < .8

    def send(self, o):
        c, _, h, _, _ = self.size
        z = bottom(o['target'], c, h)
        if self.empty_above_rack(o, z):
            # Empty hand still above the rack. Clear before trying again.
            self.hand('clear', 15, self.pre)
            return
        self.scan_z = self.lift
        self.move('send', self.cross, self.high, [*self.station, self.scan_z, 0], self.grip)
        self.go('scan', 43)

    def read(self, o, phase):
        st = self.station
        if not o['events']['scanned'] and phase == 'scan':
            self.move('adjust', 27, [*st, self.scan_z, 0], [*st, .080, 0], self.grip)
            self.scan_z = .080
            self.go('rescan', 52)
            return
        _, w, h, _, _ = self.size
        z = bottom(o['target'], st, h)
        shift, tilt = held_pose(o['target'], st, w, h, z)
        self.slip = 0. if z is None else np.clip(self.scan_z-z, 0., .028)
        boosted = self.lift + np.clip(1.55*self.slip-.003, 0., .028)
        if phase == 'rescan':
            self.move('raise', 32, [*st, self.scan_z, 0], [*st, boosted, 0], self.grip)
            self.scan_z = boosted
        # End-of-travel and unloading bias measured over the development sweep.
        correction = np.clip(shift + [.0003, .0009] + self.trim, -.004, .004)
        self.ref = self.anchor - correction
        self.inspect = self.slip > .00125 or np.max(abs(tilt)) > .028
        self.over = [*self.ref, boosted, 0]
        self.move('bring', self.cross, [*st, self.scan_z, 0], self.over, self.grip)

    def descend(self, o):
        # Use fresh rim height to update the creep estimate before insertion.
        # The camera lags by 4--5 ticks; the carry has constant nominal z here.
        z = bottom(o['target'], self.ref, self.size[2])
        if self.empty_above_rack(o, z):
            self.hand('clear', 15, self.pre)
            return
        sag = self.slip * 1.85
        if z is not None:
            sag = np.clip(self.over[2]-z, 0., .031) + .32*self.slip
        if self.inspect and z is not None:
            _, w, h, _, _ = self.size
            shift, tilt = held_pose(o['target'], self.ref, w, h, z)
            pivot = np.array([*(self.ref+shift), z+h/2])
            # Continued creep and finger opening move the lower edge after
            # the last visual fix. Feed forward a bounded release offset.
            drift = np.array([-.60, .32])*min(.005, self.slip) + [0, .00065]
            delta = np.clip(self.anchor-pivot[:2]-self.trim-drift, -.005, .005)
            self.align = pivot, np.r_[delta, 0.], -np.clip(tilt, -.055, .055), self.over[2]
        extra = .00185 + np.clip(sag, 0., .035)
        low = [*self.ref, extra, 0]
        self.move('replace', 32, self.over, low, self.grip)
        self.go('rest', 6)
        self.hand('unload', 10, self.contact)
        self.hand('release', 11, self.pre)
        self.move('withdraw', 22, low, [*self.ref, self.hover, 0], self.pre)

    def step(self, o):
        # Count callbacks rather than elapsed ticks so a slow callback does
        # not skip a waypoint or produce a compensating velocity spike.
        if self.cycle != o['cycle']:
            self.cycle = o['cycle']
            self.path = None
            self.retry = 0
            self.observe_since = o['t']
        if self.path is None:
            info = measure(o['target'], o['order']['rack'])
            if info is None:
                waiting = o['t']-self.observe_since < 1.5
                return np.asarray(o['cmd']).copy(), 'observe' if waiting else 'stop'
            self.plan(np.asarray(o['q']), o['order'], info)
        if not self.path:
            if not o['events']['scanned'] and self.retry == 0 and o['t'] < 28.:
                self.path = None
                self.observe_since = o['t']
                self.retry += 1
                return self.last, 'recheck'
            return self.last, 'done'
        name, n, to = self.path[0]
        self.k += 1
        u = blend(self.k/n)
        if to is not None:
            self.last = to(u) if callable(to) else self.start*(1-u)+to*u
        reading = name in ('scan', 'rescan')
        if self.k >= n or (reading and o['events']['scanned'] and self.k >= 13):
            self.start = self.last.copy()
            self.path.pop(0)
            self.k = 0
            if name == 'lift':
                self.send(o)
            elif reading:
                self.read(o, name)
            elif name == 'bring' and self.inspect:
                self.go('inspect', 13)
            elif name in ('bring', 'inspect'):
                self.descend(o)
            elif name == 'withdraw':
                self.placed = True
        return self.last, name
