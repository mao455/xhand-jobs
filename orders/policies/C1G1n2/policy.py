"""C1, one opposed three-finger grasp across the two parts."""
from pathlib import Path
import numpy as np


class Arm:
    """Calibrated 7R chain. Each joint turns about the link's local z axis."""
    def __init__(self, positions, frames, target):
        self.positions = positions
        self.frames = frames
        self.target = target
        self.jac = np.empty((6, 7))
        self.origins = np.empty((7, 3))
        self.damping = 1e-7 * np.eye(6)

    def solve(self, goal, seed, iterations=3):
        q = seed.copy()
        J = self.jac
        for _ in range(iterations):
            c, s = np.cos(q), np.sin(q)
            u = np.eye(3)
            p = np.zeros(3)
            for j in range(7):
                p += u @ self.positions[j]
                u = u @ self.frames[j]
                self.origins[j] = p
                J[3:, j] = u[:, 2]
                u = u @ [[c[j], -s[j], 0], [s[j], c[j], 0], [0, 0, 1]]
            p += u @ self.positions[7]
            delta = self.target @ (u @ self.frames[7]).T
            skew = .5 * (delta - delta.T)
            e = np.array([*(goal-p), skew[2,1], skew[0,2], skew[1,0]])
            if e @ e < 1e-20:
                break
            J[:3] = np.cross(J[3:].T, p-self.origins).T
            q += J.T @ np.linalg.solve(J @ J.T + self.damping, e)
        return q


class Policy:
    streams = ()
    force = 2.5
    engage = .004
    air = .060
    gap = .007

    def __init__(self):
        with np.load(Path(__file__).with_name('bundle') / 'setup.npz') as config:
            self.profiles = config['profiles']
            c, s = np.cos(.30), np.sin(.30)
            # +90 yaw, -0.30 pitch about the line of fingers
            self.arm = Arm(config['positions'], config['frames'],
                           np.array([[0., s, c], [-1., 0., 0.], [0., -c, s]]))
        self.n = 0

    def plan(self, order, home):
        w, _, h = order['drawings'][0][0][1]
        src = np.mean(order['stands'], axis=0)
        dst = order['bins']['goal']
        # Palm to contact centre, in world axes
        offset = np.array([-.084, .006, -.109])
        pick = np.array([src[0], src[1], src[4] + h/2 + self.engage]) - offset
        place = np.array([dst[0]-.019, dst[1], dst[4]+h/2+self.engage+self.gap]) - offset
        above = pick + [0., 0., .092]
        high = pick + [0., 0., self.air]
        across = np.array([place[0], place[1], high[2]])
        start = self.arm.solve(above, np.array([-.16,.28,-.14,1.37,.17,.81,-3.52]), 6)
        self.qa = start
        self.home = np.array(home)
        k = np.clip((1000*w-28)/2, 0., 2.)
        i = min(int(k), 1)
        touch, retreat, preload = self.profiles[i] + (k-i)*(self.profiles[i+1]-self.profiles[i])
        opened = touch + 7*retreat
        held = touch + self.force*preload
        # (control ticks, phase, palm endpoint, finger endpoint)
        self.moves = [
            (87, 'approach', above, opened),
            (51, 'descend', pick, opened),
            (10, 'align', pick, opened),
            (32, 'close', pick, touch),
            (12, 'grip', pick, held),
            (8, 'grip', pick, held),
            (44, 'lift', high, held),
            (115, 'carry', across, held),
            (55, 'lower', place, held),
            (10, 'lower', place, held),
            (24, 'release', place, opened),
            (12, 'release', place, opened),
            (54, 'withdraw', across+[0.,0.,.055], opened),
        ]

    def step(self, o):
        if self.n == 0:
            self.plan(o['order'], o['cmd'])
        self.n += 1
        n = self.n
        for i, (duration, phase, end, hand) in enumerate(self.moves):
            if n > duration:
                n -= duration
                continue
            u = n / duration
            a = u**3 * (10+u*(6*u-15))
            if i == 0:
                return self.home + a*(np.concatenate((self.qa, hand))-self.home), phase
            _, _, begin, prev = self.moves[i-1]
            if begin is not end:
                self.qa = self.arm.solve(begin+a*(end-begin), self.qa)
            return np.concatenate((self.qa, prev+a*(hand-prev))), phase
        return np.concatenate((self.qa, self.moves[-1][3])), 'done'
