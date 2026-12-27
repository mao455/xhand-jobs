import numpy as np
from robot import DOWN, rz, rx

PITCH = -0.38
# width (mm), thumb joints 0:3, middle proximal, thumb support Y (mm),
# contact depth below palm (mm). Fitted on the public collision surfaces.
# The remaining fingers are extended to stay above the tray walls.
TABLE = np.array(
    [
        [26, 1.4817, 0.6521, 0.45, 1.1451, 59.76, 131.7],
        [30, 1.4788, 0.6661, 0.45, 1.0513, 60.97, 131.22],
        [34, 1.4691, 0.7119, 0.45, 0.9063, 64.88, 129.52],
        [38, 1.4772, 0.626, 0.6036, 0.87, 62.81, 128.93],
        [40, 1.4835, 0.5759, 0.6713, 0.87, 60.81, 128.92],
    ]
)


class Grip:
    def __init__(self, width, angle, force=1.0, space=1.0):
        self.width = width
        w = 1000 * width
        a, b, c, e, y, z = [np.interp(w, TABLE[:, 0], v) for v in TABLE.T[1:]]
        self.S = rz(angle)
        self.R = self.S @ rx(PITCH) @ DOWN
        self.off = self.S @ np.array([-0.004, (y + w / 2) * 0.001, -z * 0.001])
        self.hand = np.array(
            [a, b, c, 0, 0.015, 0.015, e, 1.37 - e, 0.015, 0.015, 0.015, 0.015]
        )
        self.pre = (
            self.hand - np.array([0, 0.04, 0, 0, 0, 0, 0.039, 0, 0, 0, 0, 0]) * space
        )
        self.close = (
            self.hand
            + np.array([0, 0.019, 0.010, 0, 0, 0, 0.019, 0.011, 0, 0, 0, 0]) * force
        )

    def ik(self, r, p, q):
        return r.ik(np.asarray(p) - self.off, self.R, q)


def ease(n):
    t = np.arange(1, n + 1) / n
    return t * t * (3 - 2 * t)
