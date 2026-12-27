"""J2. Sense the batch, take stems between thumb and two fingers, one at a time.

scan -> approach/return -> descend -> close -> load -> lift -> inspect
     -> carry -> lower -> unload -> open -> withdraw -> audit -> next job -> done
Retry a verified miss once, then switch to an unassigned standing part.
The only external input is the current observation. SI throughout.
"""
import numpy as np
from geometry import planes
from robot import Robot, rz


# Bound requests relative to the applied target even after an interrupted
# close. The workstation keeps its own independent rate and torque limits.
MAX_STEP = .99*np.repeat([3., 5.], [7, 12])/60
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
    clearance = .158      # safe transfer height, including when a part is held
    retreat = .180        # final hand separation is measured with the fingers open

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
        # Use the outside columns first for one per cup. For five, reach
        # behind the side that needs three pieces.
        pick = 1 if blue > green else 2
        front = ([4,7] if blue+green == 2 else
                 [4,5,7] if blue+green == 3 and blue == 2 else
                 [4,6,7] if blue+green == 3 else [4,5,6,7])
        priority = list(dict.fromkeys(front + [4,5,6,7,pick,1,2,0,3]))
        ranked = sorted(priority, key=lambda i: self.data[i][1] is None)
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
        self.R, self.off, self.op, self.touch, self.dq = planes(self.r, self.w, center_x=.00525, pitch=-.015, spacing=.007)
        jobs = list(self.jobs())
        spare = set(range(8)) - {j for j,_ in jobs}
        for i, (j, dst) in enumerate(jobs):
            while True:
                self.j = j
                outcome = yield from self.transfer(j, dst, i == 0 and not hasattr(self, 'p'),
                                                   i == len(jobs)-1)
                if outcome != 'miss':
                    break
                # A quota can be reassigned only when the original is known
                # to be upright in red. Never compensate on occlusion alone.
                available = sorted(spare, key=lambda k: np.linalg.norm(self.data[k][0]-dst))
                for k in available:
                    xy, c, _ = self.data[k]
                    fresh = self.standing(c, xy)
                    if fresh is not None:
                        self.data[k] = (fresh[:2], c, fresh[2])
                        j = k
                        spare.remove(k)
                        yield self.q.copy(), 'reserve'
                        break
                else:
                    break
        if hasattr(self, 'p') and self.p[2] < self.retreat:
            yield from self.shift(np.r_[self.p[:2], self.retreat], self.op, 18, 'retreat')
        while True:
            yield self.q.copy(), 'done'

    def transport(self, b, color, z, n):
        """Match each delayed depth observation to the measured palm at exposure.
        Estimate how far the lowest visible edge has moved relative to the hand.
        """
        history, slips = {}, []
        last = -1.
        for command in self.shift(b, None, n, 'carry', 0.):
            o = self.o
            palm, rotation = self.r.fk(o['q'])
            pinch_z = palm[2]+(rotation@self.R.T@self.off)[2]
            history[round(o['t']*60)] = pinch_z
            stamp = o['stamp']
            height = history.get(round(stamp*60))
            if height is not None and stamp > last:
                last = stamp
                pts = o['clouds'].get(color)
                if pts is not None and len(pts) >= 180:
                    bottom = np.quantile(pts[:,2], .002)
                    slip = height-z+.005-bottom
                    if -.004 < slip < .020:
                        slips.append(slip)
            yield command
        if len(slips) < 3:
            return .008
        # Leave 4 mm over the floor, including a short projection for
        # continued creep during lowering. Bound the added clearance.
        return .004+np.clip(1.4*np.median(slips[-5:]), 0., .012)

    def transfer(self, j, dst, first, final):
        src, color, yaw = self.data[j]
        for attempt in range(2):
            if self.o['t'] > self.order['limit']-9:
                return 'timeout'
            a = np.r_[src, self.clearance]
            b = np.r_[dst, self.clearance]
            if first and not attempt:
                arm = self.pose(a, yaw)
                initial = self.q.copy()
                diff = np.r_[arm, self.op]-initial
                n = 33
                for step in range(1, n+1):
                    u = step/n
                    self.q = initial+diff*(u*u*(3-2*u))
                    yield self.q.copy(), 'approach'
            else:
                n = 21 + int(66*np.linalg.norm(a-self.p))
                yield from self.shift(a, self.op, n, 'return', yaw)
            z = self.z - attempt*.001
            yield from self.shift(np.r_[src, z], None, 22, 'descend')
            yield from self.shift(None, None, 8, 'settle')
            yield from self.shift(None, self.touch, 12, 'close')
            load = self.force + attempt*1.2
            yield from self.shift(None, self.touch+self.dq*load, 7, 'load')
            yield from self.shift(None, None, 4, 'grasp')
            if self.resistance() < .003 and not attempt:
                yield from self.shift(None, self.touch+self.dq*(load+1.5), 8, 'tighten')
            yield from self.shift(a, None, 23, 'lift')
            yield from self.shift(None, None, 6, 'inspect')
            fit = self.standing(color, src)
            if fit is not None and self.resistance() <= .0015:
                self.q[7:] = self.o['cmd'][7:]
                yield from self.shift(None, self.op, 14, 'reopen')
            else:
                n = 21 + int(88*np.linalg.norm(dst-src))
                release = yield from self.transport(b, color, z, n)
                yield from self.shift(np.r_[dst, z+release], None, 25, 'lower')
                yield from self.shift(None, None, 8, 'place')
                yield from self.shift(None, self.touch, 7, 'unload')
                yield from self.shift(None, self.op, 10, 'open')
                yield from self.shift(None, None, 2, 'wait')
                if final:
                    b[2] = self.retreat
                yield from self.shift(b, None, 24 if final else 20, 'withdraw')
                yield from self.shift(None, None, 6, 'audit')
                for check in range(2):
                    if self.at_slot(color, dst):
                        yield self.q.copy(), 'located'
                        return 'located'
                    fit = self.standing(color, src)
                    if fit is not None:
                        break
                    if not check:
                        yield from self.shift(None, None, 8, 'audit')
                if fit is None:
                    yield self.q.copy(), 'uncertain'
                    return 'uncertain'
            src, yaw = fit[:2], fit[2]
        return 'miss'

    def step(self, o):
        self.o = o
        if self.gen is None:
            self.gen = self.run()
        target, phase = next(self.gen)
        active = np.asarray(o['cmd'])
        return np.clip(target, active-MAX_STEP, active+MAX_STEP), phase
