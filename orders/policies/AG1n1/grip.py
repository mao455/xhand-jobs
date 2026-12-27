import numpy as np
from robot import Robot, rz, rx, DOWN

# width, pitch, thumb swivel/flex, mid/ring flex, cy, cz
TABLE = np.array(
    [
        [26, -0.3737, 1.5772, 0.7810, 1.0267, 0.9756, 76.61, -142.78],
        [28, -0.3857, 1.5833, 0.7646, 1.0203, 0.9695, 74.75, -144],
        [30, -0.3979, 1.5854, 0.7489, 1.0143, 0.9639, 72.82, -145.25],
        [32, -0.4090, 1.5875, 0.7329, 1.0084, 0.9583, 71.01, -146.37],
        [36, -0.4264, 1.5970, 0.6994, 0.9966, 0.9469, 67.83, -148.09],
        [38, -0.4347, 1.5992, 0.6827, 0.9908, 0.9413, 66.27, -148.91],
        [40, -0.4422, 1.6014, 0.6658, 0.9851, 0.9358, 64.78, -149.64],
    ]
)


class Grip:
    def __init__(self, w, opening=5, preload=1.7):
        a, b, c, e, f, cy, cz = [np.interp(w, TABLE[:, 0], col) for col in TABLE.T[1:]]
        self.offset = np.array([6, cy, cz])
        self.R = rx(a) @ DOWN
        self.touch = np.array(
            [
                b,
                c,
                0.19,
                0,
                0.015,
                0.015,
                e,
                1.86 + a - e,
                f,
                1.86 + a - f,
                0.015,
                0.015,
            ]
        )
        self.pre = self.touch - opening * np.array(
            [0, 0.011, 0, 0, 0, 0, 0.011, 0, 0.011, 0, 0, 0]
        )
        self.squeeze = self.touch + preload * np.array(
            [0, 0.0048, 0.0038, 0, 0, 0, 0.0025, 0.0018, 0.0025, 0.0018, 0, 0]
        )

    def arm(self, r, seed, xyz, yaw):
        Z = rz(yaw)
        return r.ik((xyz - Z @ self.offset) * 0.001, Z @ self.R, seed)


def smooth(x):
    return x * x * (3 - 2 * x)


class Slider(Grip):
    def __init__(self):
        self.offset = np.array([-4.0, 142.74, -130.25])
        self.R = rx(-0.4) @ DOWN
        self.pre = np.array(
            [1.70, -0.94, 0.15, 0, 0.02, 0.02, 0.36, 0.69, 0.02, 0.02, 0.02, 0.02]
        )
