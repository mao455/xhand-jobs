"""C1. Simultaneous three-point pinch on the two outside faces."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

DATA = Path(__file__).resolve().parent / 'bundle' / 'hand.npz'
DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
TURN = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])


def smooth(x):
    """Rest to rest with zero velocity and acceleration at each endpoint."""
    return x**3 * (10 + x * (-15 + 6*x))


class Arm:
    """Seven revolute joints, with world axes and lever arms measured at home."""

    def __init__(self, data):
        self.q0 = data['home'][:7]
        self.axes = data['axes']
        self.links = np.diff(np.vstack([data['anchors'], data['palm']]), axis=0)
        self.base = data['anchors'][0]
        self.rot0 = data['rotation']

    def ik(self, seed, pos, rot):
        q = seed.copy()
        for _ in range(25):
            # Product of rotations of the joints from the shoulder to the tool.
            rm = Rotation.from_rotvec((q-self.q0)[:, None] * self.axes).as_matrix()
            for j in range(1, 7):
                rm[j] = rm[j-1] @ rm[j]
            # Suffix sums give vectors from each hinge to the palm.
            links = np.einsum('ijk,ik->ij', rm, self.links)
            arm = links[::-1].cumsum(axis=0)[::-1]
            err = np.empty(6)
            err[:3] = pos - self.base - arm[0]
            err[3:] = Rotation.from_matrix(rot @ (rm[6] @ self.rot0).T).as_rotvec()
            if err @ err < 1e-16:
                break
            axes = np.einsum('ijk,ik->ij', rm, self.axes)
            jac = np.concatenate((np.cross(axes, arm), axes), axis=1).T
            dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6)*1e-7, err)
            q += dq / max(1., np.max(np.abs(dq))/.24)
        return q


class Policy:
    streams = ()
    depth = 27.    # mm below the top of the pair
    force = 4.     # nominal N on each side via the position servo
    drop = 1.      # nominal mm between the block bottoms and tray at unloading
    fly = 52.      # lift above the supporting posts, mm
    travel = 96   # control steps across the workstation

    def __init__(self):
        with np.load(DATA) as dat:
            self.data = dict(dat)
        self.arm = Arm(self.data)
        self.seq = None

    def grasp(self, width):
        # Offline pad solutions use the combined width after closing the gap.
        span = width * 2000
        lo, hi = (56, 60) if span <= 60 else (60, 64)
        u = np.clip((span - lo) / (hi - lo), 0., 1.)

        def value(k):
            return (1-u)*self.data[k+str(lo)] + u*self.data[k+str(hi)]

        fingers = value('hand')
        pre = fingers + 6*value('opening')
        hold = fingers + self.force*value('preload')
        tilt = Rotation.from_rotvec([value('pitch'), 0, 0]).as_matrix()
        # Turn so that the thumb is on +x and the other two pads on -x.
        rot = TURN @ tilt @ DOWN
        off = (TURN @ value('offset') + [0, 0, self.depth]) / 1000
        return rot, off, pre, fingers, hold

    def movement(self, order):
        width, _, h = order['drawings'][0][0][1]
        rot, off, pre, fingers, hold = self.grasp(width)
        stands = np.array(order['stands'])
        goal = order['bins']['goal']
        pick = np.array([*stands[:, :2].mean(axis=0), stands[0, 4]+h]) - off
        place = np.array([*goal[:2], goal[4]+h+self.drop/1000]) - off
        above = pick + [0, 0, .112]
        up = pick + [0, 0, self.fly/1000]
        dest = np.array([*place[:2], up[2]])

        home = self.data['home']
        q = self.arm.ik(home[:7], above, rot)
        approach = np.concatenate((q, pre)) - home
        for i in range(1, 81):
            yield home + smooth(i/80)*approach, 'approach'

        # Joint interpolation for the fingers, Cartesian interpolation for the
        # palm. Keep the wrist still during contact formation and unloading.
        here, hand = above, pre
        for phase, n, xyz, target in [
            ('descend', 62, pick, pre),
            ('align', 15, pick, pre),
            ('close', 37, pick, fingers),
            ('load', 15, pick, hold),
            ('grip', 9, pick, hold),
            ('lift', 36, up, hold),
            ('transfer', self.travel, dest, hold),
            ('lower', 46, place, hold),
            ('settle', 12, place, hold),
            ('unload', 9, place, fingers),
            ('release', 25, place, pre),
            ('withdraw', 49, place+[0, 0, .13], pre),
        ]:
            for i in range(1, n+1):
                x = smooth(i/n)
                if xyz is not here:
                    q = self.arm.ik(q, here + x*(xyz-here), rot)
                yield np.concatenate((q, hand+x*(target-hand))), phase
            here, hand = xyz, target
        while True:
            yield np.concatenate((q, pre)), 'done'

    def step(self, o):
        # A delayed callback stretches the current segment without skipping
        # any commanded posture.
        if self.seq is None:
            self.seq = self.movement(o['order'])
        return next(self.seq)
