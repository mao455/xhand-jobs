"""J4 controller. Tray poses are [x_mm, y_mm, bottom_z_mm, yaw_degrees]."""
import numpy as np
from scipy.optimize import least_squares

from robot import Robot, rz
from geometry import planes


def locate(cloud, rack, z):
    """Fit vertical faces of the handle, excluding the step and top face."""
    p = cloud.astype(float) * 1000 - np.r_[rack, z]
    p = p[(p[:, 2] > 26) & (p[:, 2] < 70) &
          (abs(p[:, 0]) < 36) & (abs(p[:, 1]) < 30), :2]
    if len(p) < 60:
        return np.r_[rack + [0, -1], z, 0.], 38.
    p = p[::max(1, len(p) // 3000)]

    def residual(b):
        x, y, a, length, width = b
        c, s = np.cos(a), np.sin(a)
        u, v = (p - [x, y]).T
        side = np.maximum(abs(c*u + s*v) - length, abs(c*v - s*u) - width)
        # Weak priors in case a face is poorly observed.
        return np.r_[side, x*.2, (y+1)*.12, a*22, (length-27)*.3, (width-19)*.5]

    fit = least_squares(residual, [0., -1., 0., 27., 19.], loss='soft_l1', f_scale=.6,
                        bounds=([-3.2, -6.2, -.036, 23.6, 17.35],
                                [3.2, 4.2, .036, 30.4, 20.65]), max_nfev=25)
    x, y, a, _, w = fit.x
    width = min((35., 36., 38., 40., 41.), key=lambda m: abs(2*w - m))
    return np.r_[rack + [x, y], z, np.rad2deg(a)], width


def ramp(x):
    return x*x*x*(10. + x*(-15. + 6.*x))


class Move:
    """Finite sequence, measured in controller callbacks so missed ticks hold position."""
    def __init__(self, r, q0, start, end, width, force=6., height=50., lift=12.5, pitch=-.12):
        self.r = r
        self.initial = q0.copy()
        self.arm = q0[:7].copy()
        self.R, self.off, self.open, self.contact, self.dq = planes(r, width*.001, pitch=pitch)
        self.off[2] -= .001*height
        pinch = self.contact + self.dq*force
        self.grip = pinch.copy()
        self.start = start.copy()
        self.above = start + [0, 0, 70, 0]
        self.pre = np.r_[self.ik(self.above), self.open]

        # Cross the leading edge of the destination fixture only after clearing
        # the roof above the payload. No lateral motion or turn inside the rack.
        a = start + [0, 0, lift, 0]
        b = a + [0, 118, 0, 0]
        c = b.copy()
        c[2] = 34.
        d = end.copy()
        d[2] = 34.
        e = end + [0, 0, 2., 0]
        f = e + [0, 0, 100, 0]
        self.steps = [
            ('approach', 43, self.above, self.open),
            ('lower', 39, start, self.open),
            ('settle', 6, start, self.open),
            ('touch', 21, start, self.contact),
            ('pinch', 12, start, pinch),
            ('hold', 5, start, pinch),
            ('trim', 12, start, self.grip),
            ('lift', 21, a, self.grip),
            ('exit', 69, b, self.grip),
            ('clear', 21, c, self.grip),
            ('carry', 94, d, self.grip),
            ('seat', 36, e, self.grip),
            ('unload', 13, e, self.contact),
            ('open', 20, e, self.open),
            ('withdraw', 39, f, self.open)]
        self.finish = None

    def ik(self, x):
        A = rz(np.deg2rad(x[3]))
        self.arm = self.r.ik(x[:3]*.001 - A @ self.off, A @ self.R, self.arm)
        return self.arm

    def trim(self, q):
        # At rest, the three servo deflections scaled by the plane Jacobians
        # give estimates of total preload. Apply a bounded correction equally
        # to both sides, with each opposing finger taking half the increment.
        k = np.array([1, 6, 8])
        estimate = (self.grip[k] - q[k+7]) / self.dq[k]
        compression = .5*estimate[0] + .25*(estimate[1]+estimate[2])
        self.grip += self.dq * np.clip(1.08*(5.8-compression), -5.5, 6.3)

    def run(self, tick, q):
        if self.finish is not None:
            return self.finish.copy(), 'done'
        last_x, last_hand = self.above, self.open
        for name, duration, x, hand in self.steps:
            if tick < duration:
                p = ramp(tick / duration)
                if name == 'approach':
                    self.ref = x
                    return self.initial + p*(self.pre - self.initial), name
                if name == 'trim' and tick == 0:
                    self.trim(q)
                self.ref = last_x + p*(x - last_x)
                return np.r_[self.ik(self.ref), last_hand + p*(hand - last_hand)], name
            last_x, last_hand = x, hand
            tick -= duration
        self.ref = last_x
        self.finish = np.r_[self.ik(last_x), last_hand]
        return self.finish.copy(), 'done'


class Policy:
    def __init__(self):
        self.r = Robot()
        self.move = None
        self.frames = []
        self.stamp = -1.
        self.tick = 0

    def step(self, o):
        if self.move is None:
            order = o['order']
            if o['stamp'] > self.stamp:
                self.frames.append(o['clouds'][order['primary']])
                self.stamp = o['stamp']
            if len(self.frames) < 5 and o['t'] < 1.:
                return np.array(o['cmd']), 'localize'
            cloud = np.vstack(self.frames) if self.frames else np.empty((0, 3))
            start, w = locate(cloud, np.array(order['rack'])*1000, order['deck_z']*1000)
            end = np.r_[np.array(order['goal'])*1000, order['yaw_deg']]
            self.move = Move(self.r, np.array(o['cmd']), start, end, w)
        result = self.move.run(self.tick, np.asarray(o['q']))
        self.tick += 1
        return result
