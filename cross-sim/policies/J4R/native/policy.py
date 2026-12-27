"""J4. Locate -> descend -> balance pinch -> verify lift -> extract -> clear
-> turn/translate -> land -> unload -> withdraw. Before extraction a failed
pinch/lift leads to a set-down, retreat and one new localization and attempt.
All state is per order. World units are metres, angles are radians.
"""
import numpy as np
import robot
from geometry import planes

VERSION = 'v2'
WIDTHS = np.array([35., 36., 38., 40., 41.])


def estimate(points, rack, z):
    """Fit the four vertical handle planes, with a shared yaw, in millimetres."""
    p = (points - np.r_[rack, z]) * 1000.
    x, y, h = p.T
    # Above any flange, below the top and away from the object's outer rim.
    p = p[(abs(x) < 36) & (abs(y) < 30) & (h > 28) & (h < 70), :2]
    if len(p) < 80:
        return None
    theta = 0.
    mid = np.array([0., -1.])
    span = np.array([54., 38.])
    for i in range(5):
        R = robot.rz(theta)[:2, :2]
        u = (p - mid) @ R
        offsets = []
        slope = weight = 0.
        for k in [0, 1]:
            vals = []
            cross = u[:, 1-k]
            strip = abs(cross) < span[1-k]/2 - (4 if i else 7)
            for sign in [-1, 1]:
                valid = strip & (sign*u[:, k] > span[k]/2 - (5 if i else 10))
                if valid.sum() < 12:
                    return None
                a = u[valid, k]
                b = cross[valid]
                inlier = abs(a - np.median(a)) < 2.
                a, b = a[inlier], b[inlier]
                if len(b) < 8:
                    return None
                vals.append(a.mean())
                b = b - b.mean()
                slope += (-1 if k == 0 else 1) * (a @ b)
                weight += b @ b
            span[k] = vals[1] - vals[0]
            offsets.append(np.mean(vals))
        mid += R @ offsets
        theta = np.clip(theta + slope/max(weight, 1), -.036, .036)
    if (abs(mid[0]) > 4 or abs(mid[1]+1) > 6 or
            not 33 < span[1] < 43 or not 46 < span[0] < 62):
        return None
    width = WIDTHS[np.argmin(abs(WIDTHS-span[1]))]
    return np.r_[rack + mid*.001, z], theta, width*.001


def ease(f):
    """Quintic interpolation with zero endpoint speed and acceleration."""
    return f*f*f*(10 + f*(-15 + 6*f))


class Policy:
    grip = 6.5       # initial nominal preload, N on thumb
    depth = .055     # centre of pinch above tray bottom
    spacing = .007   # opening per side
    lift = .0126     # 16 mm headroom, 8 mm rise to clear the goal guides

    def __init__(self):
        self.r = robot.Robot()
        self.attempt = 0
        self.reset_observation(-1.)

    def reset_observation(self, stamp):
        self.ready = False
        self.points = []
        self.stamp = stamp
        self.tick = 0

    def begin(self, o, fit):
        self.src, self.yaw, self.w = fit
        order = o['order']
        self.goal = np.array(order['goal'])
        self.target_yaw = np.deg2rad(order['yaw_deg'])
        # Equalize thumb and mean opposing contact heights as aperture varies.
        pitch = -.08 - .006*(self.w*1000 - 38)
        self.R, self.off, self.pre, self.touch, self.dq = planes(
            self.r, self.w, pitch=pitch, spacing=self.spacing)
        self.off[2] -= self.depth
        self.load = self.grip + self.attempt
        self.grasp = self.touch + self.load*self.dq
        self.seed = np.array(o['q'][:7])
        self.start = np.array(o['q'])
        self.approach = self.solve(self.src + [0, 0, .085], self.yaw, self.pre)
        self.ready = True
        self.recovering = False
        self.attempt += 1
        self.plan(order['rack'][1])

    def solve(self, p, a, hand):
        U = robot.rz(a)
        self.seed = self.r.ik(p - U@self.off, U@self.R, self.seed)
        return np.r_[self.seed, hand]

    def plan(self, rack_y):
        s, g, y, t = self.src, self.goal, self.yaw, self.target_yaw
        u = s + [0, 0, self.lift]
        # By the end of extraction the rearmost payload clears the roof.
        v = np.array([s[0], rack_y + .110, u[2]])
        h = np.r_[v[:2], .045]
        a = s + [0, 0, .085]
        self.nodes = [
            ('above',     0, a, y, self.pre),
            ('approach', 72, a, y, self.pre),
            ('descend',  54, s, y, self.pre),
            ('close',    23, s, y, self.touch),
            ('load',     15, s, y, self.grasp),
            ('balance',  26, s, y, self.grasp),
            ('lift',     29, u, y, self.grasp),
            ('inspect',   9, u, y, self.grasp),
            ('extract',  94, v, y, self.grasp),
            ('clear',    36, h, y, self.grasp),
            ('carry',   125, np.r_[g[:2], h[2]], t, self.grasp),
            ('land',     63, g, t, self.grasp),
            ('unload',   15, g, t, self.touch),
            ('open',     24, g, t, self.pre),
            ('withdraw', 51, g + [0, 0, .100], t, self.pre)]
        self.ends = np.cumsum([n[1] for n in self.nodes])

    def reaction(self, o):
        # Static servo deflections normalized by mesh-based radians per N.
        j = np.array([1, 6, 8])
        return (np.asarray(o['cmd'])[7+j] - np.asarray(o['q'])[7+j]) / self.dq[j]

    def retry(self, pos):
        s, y = self.src, self.yaw
        self.recovering = True
        self.nodes = [
            ('hold',     0, pos, y, self.grasp),
            ('replace', 33, s, y, self.grasp),
            ('relax',   19, s, y, self.touch),
            ('release', 25, s, y, self.pre),
            ('retreat', 52, s + [0, 0, .085], y, self.pre),
            ('settle',  16, s + [0, 0, .085], y, self.pre)]
        self.ends = np.cumsum([n[1] for n in self.nodes])
        self.tick = 0

    def lift_verified(self, o):
        # After 9 still ticks the delayed image is from the lift plateau.
        if np.min(self.reaction(o)) < 1.:
            return False
        cloud = o['clouds'][o['order']['tray']]
        if len(cloud) < 60:
            return True  # use the finger check alone for a missed image
        bottom = np.quantile(cloud[:, 2], .02)
        return bottom > self.src[2] + .007

    def motion(self, o):
        self.tick += 1
        i = self.ends.searchsorted(self.tick)
        if i >= len(self.nodes):
            if self.recovering:
                if self.attempt >= 2:
                    return self.final, 'stop'
                self.reset_observation(o['stamp'])
                return self.final, 'relocate'
            return self.final, 'done'
        tag, duration, p, a, q = self.nodes[i]
        _, _, p0, a0, q0 = self.nodes[i-1]
        step = self.tick - self.ends[i-1]
        if tag == 'balance' and 3 <= step <= duration-5:
            reaction = self.reaction(o)
            level = .5*reaction[0] + .25*(reaction[1] + reaction[2])
            # Slow, bounded integral correction for aperture and pad compliance.
            target = 5.9 + .7*(self.attempt-1)
            self.load = np.clip(self.load + np.clip(.19*(target-level), -.33, .33), 1., 12.)
            self.grasp[:] = self.touch + self.load*self.dq
        if step == 1:
            weak = tag == 'lift' and np.min(self.reaction(o)) < 2.
            missed = tag == 'extract' and not self.lift_verified(o)
            if weak or missed:
                self.retry(p0)
                return self.final, 'weak' if weak else 'missed'
        f = ease(step/duration)
        if i == 1 and tag == 'approach':
            self.final = self.start + f*(self.approach-self.start)
        else:
            self.final = self.solve(p0+f*(p-p0), a0+f*(a-a0), q0+f*(q-q0))
        return self.final, tag

    def step(self, o):
        if not self.ready:
            order = o['order']
            if o['stamp'] > self.stamp:
                self.stamp = o['stamp']
                self.points.append(o['clouds'][order['primary']])
            if len(self.points) < 5:
                return np.asarray(o['cmd']), 'observe'
            rack = np.array(order['rack'])
            z = order['deck_z']
            fit = estimate(np.concatenate(self.points[-5:]), rack, z)
            if fit is None:
                if len(self.points) < 18:
                    return np.asarray(o['cmd']), 'resample'
                # Retain the public rack prior and use deflection feedback.
                fit = np.r_[rack + [0, -.001], z], 0., .038
            self.begin(o, fit)
        return self.motion(o)
