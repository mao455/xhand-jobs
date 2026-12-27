"""Vertical three-finger grasp and single-finger pusher, calibrated in Cedar.

Offsets are in metres in the yaw-aligned horizontal frame. Hand aperture is
specified in mm. Thumb, middle and ring pads approach a common contact height.
The four coefficients on the last two active fingers approximate a split load.
"""

import numpy as np
from robot import rx, DOWN

PALM_R = rx(-0.4) @ DOWN
OFFSET = np.array([0.006, 0.063, -0.135])


def hand(w):
    b = 0.63352 - 0.00560 * (w - 30)
    f = 1.215 - 0.00899 * (w - 30)
    g = f - 0.0496
    return np.array(
        [1.604, b, 0.2, 0, 0.04, 0.04, f, 1.41 - f, g, 1.41 - g, 0.04, 0.04]
    )


def close(w, N=4.0):
    return hand(w) + N * np.array(
        [0, 0.0052, 0.00425, 0, 0, 0, 0.00255, 0.00165, 0.00252, 0.0016, 0, 0]
    )


DRAG = np.array([1.6, -0.85, 0.1, 0, 0.03, 0.03, 1.0, 0.2, 0.03, 0.03, 0.03, 0.03])
D_OFFSET = np.array([-0.004, 0.1055, -0.1471])
