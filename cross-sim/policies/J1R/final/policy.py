"""J1 top pinch, metres/radians. All world observations come through step()."""
import numpy as np
from robot import Robot, rz, DOWN
from geometry import planes


def measure(points, rack):
    p = np.asarray(points, dtype=float)
    x, y = rack
    p = p[(abs(p[:, 0]-x) < .072) & (abs(p[:, 1]-y) < .050)
          & (p[:, 2] > .094) & (p[:, 2] < .165)]
    if len(p) < 200:
        return None
    top = np.percentile(p[:, 2], 94)
    top = np.median(p[abs(p[:, 2]-top) < .0016, 2])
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
        A = np.column_stack([np.ones(mid.sum()), sign[mid], uv[mid, 0]])
        cy, half, a = np.linalg.lstsq(A, uv[mid, 1], rcond=None)[0]
        yaw += np.arctan(a)
    uv = xy @ rz(yaw)[:2, :2]
    ends = uv[abs(uv[:, 1]-cy) < half-.003, 0]
    if len(ends) < 50:
        return None
    lo, hi = np.percentile(ends, [10, 90])
    cx = (np.median(ends[abs(ends-lo)<.002]) + np.median(ends[abs(ends-hi)<.002]))/2
    c = np.array(rack) + rz(yaw)[:2,:2] @ [cx, cy]
    if not (.016 < half < .022 and .144 < top < .161 and abs(yaw) < .24
            and np.linalg.norm(c-rack) < .022):
        return None
    # Lower spine is never used to define the box centre. When visible,
    # counter its eccentric mass by moving the pinch towards the spine.
    p = np.asarray(points, dtype=float)
    lower = p[(p[:, 2] > .037) & (p[:, 2] < .080), :2]
    xu = (lower-c) @ rz(yaw)[:2, 0]
    length = hi-lo-.001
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
    z = p[(abs(p[:, 0]-x)<.075) & (abs(p[:, 1]-y)<.055), 2]
    if len(z) < 300:
        return None
    lo, hi = np.percentile(z, [.4, 99.6])
    if not height-.012 < hi-lo < height+.014:
        return None
    return lo-.00055


def rim(points, xy, height):
    """Compare the same visible upper surface before lift and before release."""
    p = np.asarray(points)
    if len(p) < 500:
        return None
    z = p[(abs(p[:, 0]-xy[0]) < .060) & (abs(p[:, 1]-xy[1]) < .035)
          & (abs(p[:, 2]-height) < .012), 2]
    if len(z) < 300:
        return None
    # Require a dense upper plane. Percentiles reduce sensitivity to missing
    # depth at the edge. Never use a single high point to command a descent.
    q = np.percentile(z, [55, 70, 85])
    if q[2]-q[0] > .0012 or abs(q[1]-height) > .004:
        return None
    return q


class Policy:
    """Observe -> load -> lift -> read -> return -> release -> home -> check.
    A failed lift returns via home. A read timeout tries a second height.
    One further pickup is allowed after an unsuccessful visit.
    """
    chain_memory = True
    force = 7.2
    speed = .59
    lift = .116

    def __init__(self):
        self.r = Robot()
        # The normal initial pose does not guarantee 40 mm of clearance.
        self.park = self.r.home()
        self.park[:7] = self.r.ik([.428, -.222, .380], DOWN, self.park)
        self.cycle = None
        self.anchor = None
        self.correction = np.zeros(2)
        self.returned = None

    def pose(self, xy, dz, angle, fingers):
        rot = rz(angle)
        wrist = np.array([*xy, self.z+dz])-rot@self.offset
        self.arm = self.r.ik(wrist, rot@self.R, self.arm)
        return np.r_[self.arm, fingers]

    def go(self, name, seconds, target=None):
        self.path.append((name, round(60*seconds), target))

    def move(self, name, t, a, b, fingers):
        # a and b are (x, y, lift above the table, yaw)
        start = np.array(a)
        delta = np.array(b)-start
        def sample(u):
            x, y, dz, angle = start + delta*u
            return self.pose([x, y], dz, angle, fingers)
        self.go(name, t, sample)

    def hand(self, name, t, fingers):
        self.go(name, t, lambda u: np.r_[self.arm, (1-u)*self.start[7:]+u*fingers])

    def plan(self, q, order, info):
        c, w, h, angle, bias = info
        if self.anchor is None:
            self.anchor = c.copy()
        elif self.retry == 0 and self.returned == self.cycle-1:
            # Learn a repeatable placement offset only from a new view of a
            # settled, returned book. Keep the chain's first reference fixed.
            residual = c-self.anchor
            if np.linalg.norm(residual) < .004:
                self.correction = np.clip(self.correction-.75*residual, -.0018, .0018)
            else:
                self.correction[:] = 0.
        self.destination = self.anchor + self.correction
        self.size = info
        self.station = np.array(order['station'])
        # Align the opposing contacts vertically across thicknesses.
        pitch = np.clip(-.058 - 8.5*(w-.034), -.123, -.055)
        self.R, off, self.pre, self.contact, self.dq = planes(
            self.r, w, spacing=.006, pitch=pitch)
        self.offset = off-[bias, 0., 0.]
        self.grip = self.contact + (self.force + .9*self.retry)*self.dq
        self.z = h-.0305
        self.arm = q[:7].copy()
        above = self.pose(c, self.lift, angle, self.pre)
        self.k = 0
        self.start = self.last = q.copy()
        self.path = []
        self.go('approach', 1.05, above)
        self.move('lower', .85, [*c,self.lift,angle], [*c,0,angle], self.pre)
        self.go('settle', .15)
        self.hand('close', .39, self.contact)
        self.hand('grip', .22, self.grip)
        self.go('load', .12)
        self.move('lift', 1.25*self.speed, [*c,0,angle], [*c,self.lift,angle], self.grip)

    def send(self, o):
        c, w, h, angle, _ = self.size
        z = bottom(o['target'], c, h)
        # Confirm loss with both the camera and the spring deflections.
        dq = self.dq
        squeeze = (self.grip-np.asarray(o['q'])[7:])@dq/(dq@dq)
        if squeeze < .7 and (z is None or z < .04):
            self.hand('clear', .35, self.pre)
            self.go('home', 1.15, self.park)
            return
        self.scan_z = self.lift
        self.move('send', 2.1*self.speed, [*c,self.lift,angle],
                  [*self.station,self.scan_z,0], self.grip)
        self.go('scan', .70)

    def read(self, o, phase):
        st = self.station
        if not o['events']['scanned'] and phase == 'scan':
            self.move('adjust', .48, [*st,self.scan_z,0], [*st,.080,0], self.grip)
            self.scan_z = .080
            self.go('rescan', .83)
            return
        # Measure slip while the fully visible book is stationary. Maintain
        # overhead clearance on return and stop the descent just off the table.
        z = bottom(o['target'], st, self.size[2])
        slip = 0. if z is None else np.clip(self.scan_z-z, 0., .028)
        self.slip = slip
        boosted = self.lift + np.clip(1.55*slip-.003, 0., .028)
        if phase == 'rescan':
            self.move('raise', .48, [*st,self.scan_z,0], [*st,boosted,0], self.grip)
            self.scan_z = boosted
        ref = self.destination
        self.move('bring', 2.1*self.speed, [*st,self.scan_z,0], [*ref,boosted,0], self.grip)
        extra = .0026 + max(0., 1.98*slip-.002)
        self.move('replace', 1.25*self.speed, [*ref,boosted,0], [*ref,extra,0], self.grip)
        self.above_table = extra
        self.go('rest', .13)

    def place(self, o):
        # Use delayed depth only after settling. Leave 0.5 mm for tilt and
        # depth uncertainty, with a hard cap on the small final correction.
        ref = self.destination
        after = rim(o['target'], ref, self.size[2])
        self.trim = 0.
        if after is not None and self.before is not None:
            diff = after - self.before
            if np.ptp(diff) < .00050:
                self.trim = float(np.clip(np.median(diff)-.0005, 0., .0013))
        extra = self.above_table - self.trim
        if self.trim > 0:
            self.pose(ref, extra, 0., self.contact)

        def unload(u):
            # Complete the short wrist motion before the fingers open.
            v = blend(min(1., self.k/9))
            return np.r_[(1-v)*self.start[:7]+v*self.arm,
                         (1-u)*self.start[7:]+u*self.contact]

        self.go('unload', .22, unload)
        self.hand('release', .38, self.pre)
        self.move('withdraw', .85, [*ref,extra,0], [*ref,self.lift,0], self.pre)
        self.go('home', 1.05, self.park)

    def step(self, o):
        if self.cycle != o['cycle']:
            self.cycle = o['cycle']
            self.path = None
            self.retry = 0
            self.observe_since = o['t']
        if self.path is None:
            info = measure(o['target'], o['order']['rack'])
            if info is None:
                waiting = o['t']-self.observe_since < 1.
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
        if self.k >= n or (reading and o['events']['scanned'] and self.k >= 10):
            self.start = self.last.copy()
            self.path.pop(0)
            self.k = 0
            if name == 'load':
                self.before = rim(o['target'], self.size[0], self.size[2])
            if name == 'lift':
                self.send(o)
            if reading:
                self.read(o, name)
            if name == 'rest':
                self.place(o)
            if name == 'withdraw' and o['events']['scanned']:
                self.returned = self.cycle
        return self.last, name
