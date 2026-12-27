"""J2. Sense the batch, take stems between thumb and two fingers, one at a time.

scan -> approach/return -> descend -> close -> load -> lift -> inspect
     -> carry -> lower -> unload -> open -> withdraw -> audit -> next job -> done
One retry from height if the part is still standing in its source slot.
The only external input is the current observation. SI throughout.
"""
import numpy as np
from geometry import planes
from robot import Robot, rz


STEP_LIMIT = np.array([3.] * 7 + [5.] * 12) / 60
WIDTHS = np.array([.031, .032, .034])
GRID = np.array([[(i % 4 - 1.5)*.061, (i // 4 - .5)*.126] for i in range(8)])


def faces(points):
    """Locate a vertical stem using its central, parallel patches below the cap."""
    if points is None or len(points) < 80:
        return None
    xy = points[(points[:, 2] > .030) & (points[:, 2] < .069), :2].astype(float)
    if len(xy) < 80:
        return None
    lo, hi = np.quantile(xy, [.01, .99], axis=0)
    if not (.036 < hi[0]-lo[0] < .052 and .028 < hi[1]-lo[1] < .042):
        return None
    center = (lo + hi)*.5
    x, y = (xy-center).T
    # Remove the corners. Regress slope separately from the offset of each
    # face, since occlusion can give the two sides very different centroids.
    num = den = 0.
    patches = []
    for u, v, reach, near, sign in [(x, y, .016, .012, 1), (y, x, .012, .016, -1)]:
        for side in (-1, 1):
            ok = (abs(u) < reach) & (side*v > near)
            if ok.sum() < 12:
                patches.append(None)
                continue
            a, b = u[ok], v[ok]
            good = abs(b-np.median(b)) < .0025
            a, b = a[good], b[good]
            if len(a) < 10:
                patches.append(None)
                continue
            z = a-a.mean()
            num += sign*(z @ b)
            den += z @ z
            patches.append((a, b, sign))
    yaw = np.clip(num/(den+.0003), -.035, .035)
    edge = np.full(4, np.nan)
    for i, patch in enumerate(patches):
        if patch is not None:
            a, b, sign = patch
            edge[i] = np.median(b-sign*yaw*a)
    yl, yr, xl, xr = edge
    if .036 < xr-xl < .048:
        center[0] += (xl+xr)*.5
    width = (yr-yl)*np.cos(yaw)
    if .029 < width < .036:
        center[1] += (yl+yr)*.5
    else:
        width = np.nan
    return np.array([*center, yaw, width])


def locate(order, samples):
    """Match observations to the origin-tolerant grid. Stay within public priors."""
    nominal = np.asarray(order['stations'][0]) + GRID
    found = {}
    widths = []
    for color in order['parts']:
        if not samples[color]:
            continue
        values = np.array(samples[color])
        x, y, yaw = np.median(values[:, :3], axis=0)
        delta = np.array([x, y])-nominal
        idx = np.linalg.norm(delta, axis=1).argmin()
        if np.max(abs(delta[idx])) > .007:
            continue
        found[idx] = (np.array([x, y]), color, yaw)
        widths.extend(values[np.isfinite(values[:, 3]), 3])
    width = np.median(widths) if widths else .032
    w = float(WIDTHS[np.argmin(abs(WIDTHS-width))])
    # Only used for a missing color when another slot cannot be substituted.
    offset = np.zeros(2)
    if found:
        offset = np.clip(np.median([v[0]-nominal[i] for i,v in found.items()], axis=0),
                         -.0025, .0025)
    for i in range(8):
        if i not in found:
            found[i] = (nominal[i]+offset, None, 0.)
    return found, w


class Policy:
    force = 4.2           # nominal thumb force in N, shared by middle and ring
    z = .055              # pinch reference height above the table
    clearance = .155      # safe transfer height, including when a part is held
    release = .008        # allow some slip, keep fingers clear of the rim

    def __init__(self):
        self.r = Robot()
        self.gen = None

    def pose(self, xyz, yaw):
        turn = rz(yaw)
        arm = self.r.ik(xyz-turn@self.off, turn@self.R, self.q)
        self.p, self.yaw = xyz, yaw
        return arm

    def shift(self, p, h, n, phase, yaw=None):
        """One cubic segment, advanced once per callback, including after delays."""
        start, angle = self.p, self.yaw
        ini = self.q[7:].copy()
        for a in range(1, n+1):
            x = a/n
            f = x*x*(3-2*x)
            if p is not None:
                theta = angle if yaw is None else angle+f*(yaw-angle)
                self.q[:7] = self.pose(start+f*(p-start), theta)
            if h is not None:
                self.q[7:] = ini+f*(h-ini)
            yield self.q.copy(), phase

    def jobs(self):
        # Fill the two cups from their outer sides. Favor the row nearer
        # the destinations, and use the other row for the fifth part.
        _, blue, green = self.order['counts']
        ranked = sorted(range(8), key=lambda i: (self.data[i][1] is None, i < 4,
                        abs(i % 4 - (1 if blue > green else 2)), i))
        chosen = sorted(ranked[:blue+green], key=lambda i: self.data[i][0][0])
        for k, ids in [(1, chosen[:blue]), (2, chosen[blue:][::-1])]:
            for a, j in enumerate(ids):
                x = (a-(len(ids)-1)/2)*.063*(1 if k == 1 else -1)
                yield j, np.asarray(self.order['stations'][k])+[x, 0.]

    def resistance(self):
        # Static servo errors on both sides of the pinch, in radians.
        e = np.asarray(self.o['cmd'])-np.asarray(self.o['q'])
        return min(e[8], e[13]+e[15])

    def at_slot(self, color, dst):
        """Check the settled region by color, without claiming floor contact."""
        pts = self.o['clouds'].get(color)
        if pts is None or len(pts) < 25:
            return False
        xy = np.median(pts[:, :2], axis=0)
        return np.linalg.norm(xy-dst) < .033 and np.quantile(pts[:, 2], .90) < .093

    def standing(self, color, src):
        # After occlusion, require positive evidence of an unmoved, upright
        # stem before retrying. Never refill a slot solely on missing pixels.
        if color is None:
            return None
        pts = self.o['clouds'].get(color)
        if pts is None or len(pts) < 80:
            return None
        if np.linalg.norm(np.median(pts[:, :2], axis=0)-src) > .032:
            return None
        fit = faces(pts)
        if fit is not None and np.linalg.norm(fit[:2]-src) < .006 and np.quantile(pts[:,2], .98) > .072:
            return fit
        return None

    def run(self):
        order = self.order = self.o['order']
        self.q = np.array(self.o['q'], dtype=float, copy=True)
        samples = {c: [] for c in order['parts']}
        last = -1.
        for _ in range(18):
            if self.o['stamp'] > last:
                last = self.o['stamp']
                for c in samples:
                    estimate = faces(self.o['clouds'].get(c))
                    if estimate is not None:
                        samples[c].append(estimate)
                if min(map(len, samples.values())) >= 2:
                    break
            yield self.q.copy(), 'scan'
        self.data, self.w = locate(order, samples)
        # The smaller pitch reduces the height difference between the
        # contact points on opposite faces. Clearance checked at 34 mm.
        self.R, self.off, self.op, self.touch, self.dq = planes(self.r, self.w, pitch=-.03, spacing=.007)
        for i, (j, dst) in enumerate(self.jobs()):
            self.j = j
            src, color, yaw = self.data[j]
            for attempt in range(2):
                if self.o['t'] > order['limit']-11:
                    break
                a = np.r_[src, self.clearance]
                b = np.r_[dst, self.clearance]
                if not i and not attempt:
                    # The initial pose is high and has a different palm pitch.
                    arm = self.pose(a, yaw)
                    initial = self.q.copy()
                    diff = np.r_[arm, self.op]-initial
                    approach_ticks = 38
                    for step in range(1, approach_ticks+1):
                        u = step/approach_ticks
                        self.q = initial+diff*(u*u*(3-2*u))
                        yield self.q.copy(), 'approach'
                else:
                    n = 26 + int(55*np.linalg.norm(a-self.p))
                    yield from self.shift(a, self.op, n, 'return', yaw)
                z = self.z - attempt*.001
                yield from self.shift(np.r_[src, z], None, 27, 'descend')
                yield from self.shift(None, None, 9, 'settle')
                yield from self.shift(None, self.touch, 18, 'close')
                load = self.force + attempt*1.2
                yield from self.shift(None, self.touch+self.dq*load, 10, 'load')
                yield from self.shift(None, None, 6, 'grasp')
                if self.resistance() < .003 and not attempt:
                    yield from self.shift(None, self.touch+self.dq*(load+1.5), 8, 'tighten')
                yield from self.shift(a, None, 32, 'lift')
                yield from self.shift(None, None, 7, 'inspect')
                fit = self.standing(color, src)
                if fit is None or self.resistance() > .0015:
                    n = 32 + int(83*np.linalg.norm(dst-src))
                    yield from self.shift(b, None, n, 'carry', 0.)
                    yield from self.shift(np.r_[dst, z+self.release], None, 35, 'lower')
                    yield from self.shift(None, None, 9, 'place')
                    yield from self.shift(None, self.touch, 9, 'unload')
                    yield from self.shift(None, self.op, 15, 'open')
                    yield from self.shift(None, None, 5, 'wait')
                    yield from self.shift(b, None, 24, 'withdraw')
                    yield from self.shift(None, None, 7, 'audit')
                    if self.at_slot(color, dst):
                        yield self.q.copy(), 'located'
                        break
                    fit = self.standing(color, src)
                    if fit is None:
                        # Wait briefly for a clearer view. A missing observation
                        # must not cause the next part to be deposited here.
                        yield from self.shift(None, None, 8, 'audit')
                        if self.at_slot(color, dst):
                            yield self.q.copy(), 'located'
                            break
                        fit = self.standing(color, src)
                        yield self.q.copy(), 'uncertain'
                else:
                    # After an inhibited close the actual command can be
                    # quite different from the requested pinch. Blend from it.
                    self.q[7:] = self.o['cmd'][7:]
                    yield from self.shift(None, self.op, 14, 'reopen')
                if fit is None:
                    break
                src, yaw = fit[:2], fit[2]
        while True:
            yield self.q.copy(), 'done'

    def step(self, o):
        self.o = o
        if self.gen is None:
            self.gen = self.run()
        target, phase = next(self.gen)
        # If a previous request was inhibited, respect the same slew bounds
        # as the station, relative to the command actually in effect.
        cmd = np.asarray(o['cmd'])
        return np.clip(target, cmd-STEP_LIMIT, cmd+STEP_LIMIT), phase
