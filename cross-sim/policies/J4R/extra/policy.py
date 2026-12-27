"""J4 whole-tray delivery, 60 Hz.

observe -> approach -> descend -> enclose -> grip -> balance -> lift ->
carry -> seat -> unload -> open -> clear -> done. Stage durations are
callback counts. Failed perception or grip requests a stop. Rim tracking
is optional and freezes its last correction if no usable frame arrives.
"""
import numpy as np
from robot import Robot, rz, rx, ry
from geometry import planes


def walls(cloud, order):
    base = order['deck_z']
    p = np.asarray(cloud, dtype=float).reshape(-1,3)
    p = p[np.isfinite(p).all(axis=1) & (np.abs(p[:, :2] - order['rack']) < .047).all(axis=1)
          & (p[:, 2] < base+.085)]
    if len(p) < 120:
        return None
    top = np.quantile(p[:, 2], .97)
    p = p[(p[:, 2] > base + .027) & (p[:, 2] < top - .003), :2]
    return p if len(p)>=100 else None


def corner(cloud, order):
    """One-view fallback. Jointly fit the two visible perpendicular walls.
    Estimate their lengths from opposite endpoints, using nominal sizes.
    """
    p = walls(cloud, order)
    if p is None or len(p)<320:
        return None
    p -= order['rack']
    lo,hi = np.quantile(p,[.01,.99],axis=0)
    pos = (p>hi-.003).sum(0)
    neg = (p<lo+.003).sum(0)
    sign = np.where(pos>neg,1.,-1.)
    if sign[0] == sign[1] or (np.maximum(pos,neg) < .11*len(p)).any():
        return None
    yaw = 0.
    for _ in range(3):
        rot = rz(yaw)[:2,:2]
        q = p @ rot
        near = np.quantile(q*sign,.87,axis=0)
        u,v = (near-q*sign).T
        ix = (abs(u)<.0025) & (v>.004)
        iy = (abs(v)<.0025) & (u>.004)
        if min(ix.sum(),iy.sum()) < 50:
            return None
        x,y = q[ix],q[iy]
        # A common angular correction from slopes on both visible faces.
        a,b = x-x.mean(0),y-y.mean(0)
        denom = a[:,1]@a[:,1]+b[:,0]@b[:,0]
        if denom < 1e-3:
            return None
        yaw += (b[:,0]@b[:,1]-a[:,0]@a[:,1])/denom
    if abs(yaw)>.046:
        return None
    rot = rz(yaw)[:2,:2]
    q = (p @ rot)*sign
    edge = np.array([np.median(q[ix,0]),np.median(q[iy,1])])
    span = edge - [np.quantile(q[iy,0],.01),np.quantile(q[ix,1],.01)] + .00028
    L = min((.048,.054,.060), key=lambda d:abs(d-span[0]))
    W = min((.035,.036,.038,.040,.041), key=lambda d:abs(d-span[1]))
    if abs(L-span[0])>.002 or abs(W-span[1])>.0016:
        return None
    delta = rot @ ((edge - [.5*L,.5*W])*sign)
    if abs(delta[0])>.005 or not -.0075<delta[1]<.006:
        return None
    return np.r_[order['rack']+delta,order['deck_z'],yaw],W


def locate(cloud, order):
    """Fit all four vertical walls, allowing the top and base to be occluded."""
    base = order['deck_z']
    p = walls(cloud,order)
    if p is None:
        return None
    lo, hi = np.quantile(p, [.003, .997], axis=0)
    centre = (hi+lo)*.5
    half = (hi-lo)*.5 - .001
    yaw = 0.
    for k in range(4):
        rot = rz(yaw)[:2, :2]
        x, y = ((p-centre) @ rot).T
        a, b = half
        i = (np.abs(y) < b-.003) & (np.abs(np.abs(x)-a) < .003)
        j = (np.abs(x) < a-.003) & (np.abs(np.abs(y)-b) < .003)
        xx, yy = x[i], y[j]
        groups = [xx>0, xx<0, yy>0, yy<0]
        if min(v.sum() for v in groups) < 15:
            return None
        # Linearise x + theta*y and y - theta*x in the local frame.
        A = np.zeros((len(xx)+len(yy), 5))
        A[:len(xx), 0] = A[len(xx):, 1] = 1.
        A[:len(xx), 2] = np.sign(xx)
        A[len(xx):, 3] = np.sign(yy)
        A[:, 4] = np.r_[-y[i], x[j]] * 60.
        fit = np.linalg.lstsq(A, np.r_[xx, yy], rcond=None)[0]
        centre += rot @ fit[:2]
        half = fit[2:4]
        yaw += fit[4]*60.
    if not (.022 < half[0] < .032 and .016 < half[1] < .022 and abs(yaw)<.055):
        return None
    if np.max(abs(centre-order['rack'])) > .008:
        return None
    return np.r_[centre, base, yaw], float(2*half[1])


def rim_plane(points, prior):
    """Top of the outer rails in the measured hand frame, z=h+sx*x+sy*y.
    Interior floor and vertical walls lie below this upper envelope.
    """
    x, y, z = points.T
    rim = ((abs(x) > .039) | (abs(y) > .032)) & (abs(x)<.098) & (abs(y)<.050)
    x, y, z = x[rim], y[rim], z[rim]
    if len(x)<150:
        return None
    A = np.column_stack((np.ones_like(x), x, y))
    fit = prior
    for w in (.0022, .00115, .00088):
        e = z - A @ fit
        use = (e > -w) & (e < w+.0006)
        if use.sum()<55 or min((x[use]<-.036).sum(), (x[use]>.036).sum())<12:
            return None
        M = A[use]
        fit, _, _, sv = np.linalg.lstsq(M,z[use],rcond=None)
        if sv[-1] < .012*sv[0]:
            return None
    if not (-.006 < fit[0] < .019 and abs(fit[1]) < .22 and abs(fit[2]) < .13):
        return None
    return fit


class Policy:
    version = 9
    pad_height = .046
    force = 7.5

    def __init__(self):
        self.robot = Robot()
        self.frames = []
        self.last_stamp = -1.
        self.path = None
        self.tick = 0
        self.index = 0
        self.history = {}
        self.plane = np.array([.016,0.,0.])
        self.reference = self.plane.copy()
        self.comp = np.zeros(2)
        self.target = np.zeros(2)
        self.needs_vision = False
        self.unloaded_ticks = 0

    def track(self, o, phase):
        # Pair delayed exposures with actual joint feedback at exposure, not
        # the latest command. Skip missing stamps instead of extrapolating.
        k = round(o.get('joint_stamp',o['t'])*60)
        self.history[k] = np.asarray(o['q'])[:7].copy()
        stamp = o['stamp']
        if stamp <= self.last_stamp:
            return
        self.last_stamp = stamp
        q = self.history.get(round(stamp*60))
        cloud = o.get('clouds',{}).get(o['order']['tray'])
        if q is None or cloud is None or len(cloud)<150:
            return
        palm, rot = self.robot.fk(q)
        U = rot @ self.rotation.T
        points = (np.asarray(cloud)-palm) @ U - self.offset + [0,0,self.pad_height]
        pl = rim_plane(points,self.plane)
        if pl is None:
            return
        self.plane = pl
        if phase == 'balance':
            self.reference = .45*self.reference + .55*pl
            return
        drop, tilt = self.reference[0]-pl[0], pl[1]-self.reference[1]
        self.target[0] = min(.017, max(0.,drop-.0005))
        self.target[1] = np.clip(.70*tilt,-.085,.085) if abs(tilt)>.006 else 0.

    def ik(self, pose, fade=1.):
        frame = rz(pose[3]) @ rx(pose[4])
        dz, tilt = self.comp*fade
        # Correct around the contact, so the tilt does not lever the handle.
        wrist = frame @ ry(tilt)
        palm = pose[:3] + (self.pad_height+dz)*frame[:,2] - wrist @ self.offset
        self.arm = self.robot.ik(palm, wrist @ self.rotation, self.arm)
        return self.arm

    def plan(self, src, width, order, q):
        self.arm = q[:7].copy()
        params = dict(center_x=-.00435, thumb0=1.534, spacing=.005)
        self.rotation, self.offset, pre, touch, dq = planes(self.robot, width, **params)
        # The index base is set back 0.50 mm along the row normal.
        _, _, ipre, itouch, idq = planes(self.robot, width+.000496, **params)
        pre[4:6], touch[4:6] = ipre[6:8], itouch[6:8]
        dq[4:6] = .70*idq[6:8]
        dq[6:8] *= .64
        dq[8:10] *= .66
        self.dq = dq
        pinch = touch + self.force*dq
        src = np.r_[src, 0.]
        dst = np.r_[order['goal'], np.deg2rad(order['yaw_deg']), 0.]
        above = src + [0, 0, .082, 0, 0]
        low = src + [0, 0, .0114, 0, 0]
        land = dst + [0, 0, .002, 0, 0]
        self.initial = q.copy()
        self.first = np.r_[self.ik(above), pre]
        carry = int(np.ceil(60*(dst[1]-src[1])/.138)) + 30
        self.path = [
            ('approach', 46, above, pre),
            ('descend', 44, src, pre),
            ('enclose', 20, src, touch),
            ('grip', 16, src, pinch),
            ('balance', 12, src, pinch),
            ('lift', 24, low, pinch),
            ('carry', carry, dst + [0, 0, .032, 0, 0], pinch),
            ('seat', 44, land, pinch),
            ('unload', 16, land, touch),
            ('open', 17, land, pre),
            ('clear', 42, dst + [0, 0, .105, 0, 0], pre)
        ]

    @staticmethod
    def carry(a, b, k, n):
        # Continuous +y crossing. The integrated cubic speed ramp spends
        # 30 ticks accelerating and 30 braking, with matched slope at joins.
        def ramp(t):
            r = t/30.
            return 30.*r**3*(1.-.5*r) if t<30 else t-15.
        f = ramp(k)/(n-30) if k<=n/2 else 1.-ramp(n-k)/(n-30)
        y = f*(b[1]-a[1])
        def blend(l, h):
            x = max(0., min(1., (y-l)/(h-l)))
            return x*x*(3.-2.*x)
        # Spread yaw and lateral translation over the braking ramp as well.
        begin = 15 + .105*(n-30)/(b[1]-a[1])
        turn = max(0., (k-begin)/(n-begin))
        pose = a + turn*turn*(3.-2.*turn)*(b-a)
        pose[1] = a[1] + y
        pose[2] = a[2] + blend(.058,.190)*(b[2]-a[2])
        pose[4] = .078*(blend(.033,.079)-blend(.109,.191))
        return pose

    def balance(self, error):
        # Static thumb tracking error is a proxy for preload. A correction
        # changes the preload, preserving both the fitted frame and aperture.
        if .017 <= error <= .024:
            return
        new_force = np.clip(self.force + (.020-error)/.0027, 4., 15.)
        for k in range(self.index, len(self.path)):
            name, n, pose, hand = self.path[k]
            if name == 'unload':
                break
            self.path[k] = name, n, pose, hand + (new_force-self.force)*self.dq

    def step(self, o):
        if self.path is None:
            order = o['order']
            if o['stamp'] > self.last_stamp:
                self.last_stamp = o['stamp']
                cloud = o.get('clouds',{}).get(order['primary'],[])
                self.frames.append(np.asarray(cloud).reshape(-1,3))
                self.frames = self.frames[-3:]
                if len(self.frames) == 3:
                    points = np.vstack(self.frames)
                    result = locate(points, order)
                    if result is None and o['t']>=.4:
                        result = corner(points, order)
                    if result is not None:
                        self.plan(*result, order, np.array(o['q']))
            if self.path is None:
                return o['cmd'], 'stop' if o['t'] > 2 else 'observe'
        if self.index == len(self.path):
            return self.final, 'done'
        name = self.path[self.index][0]
        self.needs_vision = name in ('balance','lift','carry') or (name=='seat' and self.tick<28)
        if self.needs_vision:
            self.track(o,name)
            self.comp += np.clip(.20*(self.target-self.comp),[-.00019,-.002],[.00019,.002])
        delta = o['cmd'][8]-o['q'][8]
        if name == 'balance' and self.tick == 0:
            self.balance(delta)
        if name == 'lift' and self.tick == 0 and not .012 < delta < .039:
            return o['cmd'], 'stop'
        if name == 'carry':
            # During translation all four fingers should still be loaded.
            # Require persistent loss on both sides to suppress transients.
            row = np.asarray(o['cmd'])[11:17:2] - np.asarray(o['q'])[11:17:2]
            free = abs(delta)<.003 and np.max(abs(row))<.002
            self.unloaded_ticks = self.unloaded_ticks+1 if free else 0
            if self.unloaded_ticks >= 6:
                return o['cmd'], 'stop'
        name, count, pose, hand = self.path[self.index]
        self.tick += 1
        f = self.tick/count
        u = f*f*(3.-2.*f)
        if self.index == 0:
            action = self.initial + u*(self.first-self.initial)
        else:
            _, _, start, old = self.path[self.index-1]
            current = start + u*(pose-start)
            if name == 'carry':
                current = self.carry(start, pose, self.tick, count)
            fade = 1.-u if name == 'clear' else 1.
            action = np.r_[self.ik(current, fade), old + u*(hand-old)]
        if self.tick == count:
            self.index += 1
            self.tick = 0
            self.final = action
        return action, name
