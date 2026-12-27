"""J4 delivery. The only scene inputs are the public order and sensor stream."""
import numpy as np
from robot import Robot, rz, rx
from geometry import planes


def locate(cloud, order):
    """Fit all four vertical walls, allowing the top and base to be occluded."""
    base = order['deck_z']
    p = np.asarray(cloud, dtype=float)
    p = p[(np.abs(p[:, :2] - order['rack']) < .047).all(axis=1)]
    if len(p) < 120:
        return None
    top = np.quantile(p[:, 2], .97)
    p = p[(p[:, 2] > base + .027) & (p[:, 2] < top - .003), :2]
    if len(p) < 100:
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


class Policy:
    version = 3
    force = 7.5

    def __init__(self):
        self.robot = Robot()
        self.frames = []
        self.last_stamp = -1.
        self.path = None
        self.tick = 0
        self.index = 0

    def ik(self, pose):
        frame = rz(pose[3]) @ rx(pose[4])
        palm = pose[:3] + frame @ ([0., 0., .050] - self.offset)
        self.arm = self.robot.ik(palm, frame @ self.rotation, self.arm)
        return self.arm

    def plan(self, src, width, order, q):
        self.arm = q[:7].copy()
        params = dict(center_x=-.00525, thumb0=1.534, spacing=.005)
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
        low = src + [0, 0, .0115, 0, 0]
        out = low + [0, .120, .0016, 0, .082]
        land = dst + [0, 0, .002, 0, 0]
        self.initial = q.copy()
        self.first = np.r_[self.ik(above), pre]
        self.path = [
            ('approach', 75, above, pre),
            ('descend', 76, src, pre),
            ('enclose', 30, src, touch),
            ('grip', 20, src, pinch),
            ('balance', 14, src, pinch),
            ('lift', 37, low, pinch),
            ('extract', 116, out, pinch),
            ('raise', 40, out + [0, 0, .0184, 0, -.082], pinch),
            ('deliver', 145, dst + [0, 0, .035, 0, 0], pinch),
            ('seat', 66, land, pinch),
            ('unload', 20, land, touch),
            ('open', 24, land, pre),
            ('clear', 65, dst + [0, 0, .105, 0, 0], pre)
        ]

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
                self.frames.append(o['clouds'][order['primary']])
                self.frames = self.frames[-3:]
                if len(self.frames) == 3:
                    result = locate(np.vstack(self.frames), order)
                    if result is not None:
                        self.plan(*result, order, np.array(o['q']))
            if self.path is None:
                return o['cmd'], 'stop' if o['t'] > 2 else 'observe'
        if self.index == len(self.path):
            return self.final, 'done'
        name = self.path[self.index][0]
        delta = o['cmd'][8]-o['q'][8]
        if name == 'balance' and self.tick == 0:
            self.balance(delta)
        if name == 'lift' and self.tick == 0 and not .012 < delta < .039:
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
            if name == 'extract':
                # Lift the leading edge for the target guides while keeping
                # the trailing edge below the rack lintels.
                b = np.clip((u-.35)/.32, 0., 1.)
                current[4] = pose[4]*b*b*(3.-2.*b)
                b = np.clip((u-.53)/.24, 0., 1.)
                current[2] = start[2] + (pose[2]-start[2])*b*b*(3.-2.*b)
            action = np.r_[self.ik(current), old + u*(hand-old)]
        if self.tick == count:
            self.index += 1
            self.tick = 0
            self.final = action
        return action, name
