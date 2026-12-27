"""C3 single-hand controller. Runtime inputs are the initial command and drawing."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parent / 'bundle'
DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
# Thumb, index, middle, ring, little finger. Offsets from the fitted contact angles.
OPEN = np.array([0, -.118, .03, 0, -.067, 0, -.067, 0, -.082, 0, .063, .035])


class Arm:
    """Damped least-squares IK on the calibrated 7-axis chain, in metres."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(ROOT / 'arm.xml'))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body('right_hand_link').id
        self.J = np.empty((6, 7))

    def solve(self, seed, position):
        d, m, J, palm = self.d, self.m, self.J, self.palm
        d.qpos[:] = seed
        for _ in range(20):
            mj.mj_kinematics(m, d)
            dp = position - d.xpos[palm]
            dr = Rotation.from_matrix(DOWN @ d.xmat[palm].reshape(3, 3).T).as_rotvec()
            if dp @ dp + dr @ dr < 1e-16:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], palm)
            error = np.concatenate((dp, dr))
            d.qpos[:] += J.T @ np.linalg.solve(J @ J.T + 1.e-6 * np.eye(6), error)
        return d.qpos.copy()


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.grasps = np.array(json.loads((ROOT / 'hand.json').read_text()))
        self.plan = None
        # Palm-frame horizontal offsets, in mm, at the two pickups.
        self.rx = -10.5
        self.gx = 25.
        self.near = 95.
        self.top = 69.
        # Nominal normal preloads in N. The actual load depends on contact geometry.
        self.fred = 2.2
        self.fblue = 2.75
        self.shift = 8.

    def fingers(self, width):
        # Each entry contains unloaded contact angles and d(angle)/d(force).
        contact, gain = self.grasps[round((width - 36) / 2)].copy()
        # The pad touches below its geometric maximum because the block has a top edge.
        contact[10] -= .006
        opened = contact + OPEN
        both = contact + gain * np.r_[[self.fred] * 8, [self.fblue] * 4]
        # First eight servos remain loaded during the entire exchange.
        red = np.r_[both[:8], opened[8:]]
        return opened, both, red

    def moves(self, o):
        order = o['order']
        # Use mm in the fixture layout. Internal IK and the deployment API use SI.
        _, width, height = np.array(order['drawings'][0][0][1]) * 1000
        x0, y0, _, _, z0 = np.array(order['stands'][0]) * 1000
        x1 = order['stands'][1][0] * 1000
        x2, y2 = np.array(order['stands'][2][:2]) * 1000
        xb, yb = np.array(order['bins']['return'][:2]) * 1000
        xf, yf = np.array(order['bins']['goal'][:2]) * 1000
        q = np.array(o['cmd'])
        opened, both, red = self.fingers(width)

        y_offset = self.near + width / 2
        h = z0 + height + self.top
        start = x0 - self.rx
        drop = xb - (x1 - start)
        clear = drop - self.shift
        refill = x2 - self.gx

        def move(n, phase, x, y, z, fingers):
            # Solve only at waypoints. Smoothstep limits the peak rate to 1.5x mean.
            nonlocal q
            a = q.copy()
            position = np.array([x, y - y_offset, z]) * .001
            b = np.r_[self.arm.solve(q[:7], position), fingers]
            n = max(n, int(np.ceil(max(abs(b[:7] - a[:7])) * 34)))
            for t in range(1, n + 1):
                u = t / n
                q = a + (b - a) * (u * u * (3 - 2 * u))
                yield q, phase

        yield from move(42, 'prepare', start, y0, h + 72, opened)
        yield from move(29, 'approach', start, y0, h, opened)
        yield from move(9, 'wait', start, y0, h, opened)
        yield from move(22, 'grip', start, y0, h, both)
        yield from move(6, 'secure', start, y0, h, both)
        yield from move(24, 'lift', start, y0, h + 54, both)
        yield from move(51, 'carry1', drop, yb, h + 54, both)
        yield from move(25, 'lower', drop, yb, h - 8, both)
        yield from move(8, 'settle', drop, yb, h - 8, both)

        # Move left as blue drops, then rise clear of its entire height.
        yield from move(10, 'exchange', clear, yb, h - 8, red)
        yield from move(14, 'clear', clear, yb, h - 8, red)
        yield from move(24, 'raise', clear, yb, h + 38, red)
        yield from move(43, 'traverse', refill, y2, h + 38, red)
        yield from move(24, 'receive', refill, y2, h, red)
        yield from move(8, 'pause', refill, y2, h, red)
        yield from move(22, 'grip2', refill, y2, h, both)
        yield from move(6, 'secure2', refill, y2, h, both)

        yield from move(24, 'lift2', refill, y2, h + 54, both)
        yield from move(50, 'carry2', xf, yf, h + 54, both)
        yield from move(28, 'lower2', xf, yf, h - 18, both)
        yield from move(9, 'settle2', xf, yf, h - 18, both)
        yield from move(14, 'release', xf, yf, h - 18, opened)
        yield from move(14, 'clear2', xf, yf, h - 18, opened)
        yield from move(32, 'withdraw', xf, yf, h + 105, opened)
        while True:
            yield q, 'done'

    def step(self, o):
        if self.plan is None:
            self.plan = self.moves(o)
        return next(self.plan)
