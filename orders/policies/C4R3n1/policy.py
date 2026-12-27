"""C4. Pinch the row end to end and carry all three parts in one pass."""

import numpy as np

from robot import DOWN, Robot, rx, rz


# Palm orientation maps the closing axis to world X. The thumb is at -X.
PALM_ROTATION = rz(-np.pi / 2) @ rx(-0.377) @ DOWN
FINGER_PLANE = 0.114  # distance from palm origin towards +X in metres


def finger_poses(width, gap, force):
    """Hand targets for approach, compact row and elastic preload.

    fit.py solves the contact geometry offline. b is the single part's
    deviation from 23 mm in mm. The thumb joint interpolates three solutions
    at row widths 66, 69 and 72 mm. Index and little finger remain clear.
    """
    b = (width - 0.069) * 1000 / 3
    thumb = 0.12486685 - 0.04016476*b + 0.00034147*b*b
    contact = np.array([
        1.63, thumb, 1.36, 0, 0.30, 1.0,
        0.53845891, 0.94454109, 0.47375651, 1.00924349, 0.26, 1.0,
    ])
    # Inverse velocity Jacobian, radians per mm for each opposing side.
    closing = np.array([
        -0.00242, 0.01714 - 0.00035*b, -0.0114 + 0.0011*b, 0, 0, 0,
        0.009865, 0.00855, 0.009638, 0.00983, 0, 0,
    ])
    # J.T times nominal normal loads, divided by joint servo stiffness.
    # This is a position bias. Actual force depends on contact compliance.
    preload = np.array([
        0.000618, 0.004395, 0.002489, 0, 0, 0,
        0.002201, 0.001700, 0.002134, 0.001700, 0, 0,
    ])
    return contact - gap*closing, contact, contact + force*preload


class Policy:
    streams = ()
    gap = 10.0       # mm per side beyond the compact row
    force = 3.0      # nominal N for converting preload to joint offsets
    drop = 0.004     # m of commanded clearance before opening

    def __init__(self):
        self.robot = Robot()
        self.n = 0

    def _plan(self, o):
        self.initial = np.array(o['q'], dtype=float, copy=True)
        order = o['order']
        x, y, _, _, top = sorted(order['stands'])[1]
        gx, gy, _, _, floor, _ = order['bins']['goal']
        width = sum(drawing[0][1][0] for drawing in order['drawings'])
        opened, contact, grip = finger_poses(width, self.gap, self.force)

        # Position the opposed pads about 28-31 mm above the stand.
        # The middle and ring contact points straddle the centre by 10 mm.
        offset = FINGER_PLANE - width/2

        def pick(z):
            return np.array([x - offset, y + 0.006, z])

        def place(z):
            return np.array([gx - offset, gy + 0.006, z])

        palm_height = 0.148
        high = pick(0.285)
        low = pick(top + palm_height)
        down = place(floor + palm_height + self.drop)
        self.align = self.robot.ik(high, PALM_ROTATION, self.initial)
        self.arm = self.align
        # (stage, number of calls, final palm position, final joint target).
        self.plan = [
            ('align',   82, high,         opened),
            ('lower',   48, low,          opened),
            ('wait',    12, low,          opened),
            ('gather',  36, low,          contact),
            ('pinch',   14, low,          grip),
            ('hold',     6, low,          grip),
            ('lift',    27, pick(0.225),  grip),
            ('carry',   88, place(0.225), grip),
            ('land',    36, down,         grip),
            ('pause',    6, down,         grip),
            ('release', 21, down,         opened),
            ('leave',   36, place(0.280), opened),
            ('settle',  30, place(0.280), opened),
        ]

    def step(self, o):
        if self.n == 0:
            self._plan(o)
        # A late callback stretches time, with no skipped closing increments.
        n = self.n
        self.n += 1
        pos, hand = None, self.initial[7:]
        for phase, frames, end, fingers in self.plan:
            if n < frames:
                t = (n + 1) / frames
                f = t*t*(3 - 2*t)
                if pos is None:
                    # Reorient at safe height, interpolating from measured q.
                    arm = self.initial[:7]*(1 - f) + self.align*f
                else:
                    # Cartesian interpolation with an IK warm start.
                    self.arm = self.robot.ik(pos + (end - pos)*f, PALM_ROTATION, self.arm)
                    arm = self.arm
                return np.r_[arm, hand + (fingers - hand)*f], phase
            n -= frames
            pos, hand = end, fingers
        return np.r_[self.arm, hand], 'done'
