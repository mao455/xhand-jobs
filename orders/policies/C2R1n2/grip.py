"""Shared thumb and two independently removable opposing contacts.

All lengths here are in mm. Coordinates are relative to the palm origin,
in the world axes of robot.DOWN. Positive y points toward the bins.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot import DOWN, rx


with np.load(Path(__file__).parent / "bundle" / "pads.npz") as pads:
    THUMB, FINGER, ANCHOR, AXIS = (pads[k] for k in ("thumb", "finger", "anchor", "axis"))

PITCH = -0.12
TILT = rx(PITCH)
ORIENTATION = TILT @ DOWN
THUMB_Q = np.array([1.67, 0.10, 1.62])
DISTAL = 1.80
OPEN_MM = 7.0
PRELOAD_N = 3.0


def thumb_contact():
    # Transform the distal hull, pivots and revolute axes from the zero pose.
    a, b, c = THUMB_Q
    base = TILT @ Rotation.from_rotvec(AXIS[0] * a).as_matrix()
    prox = base @ Rotation.from_rotvec(AXIS[1] * b).as_matrix()
    distal = prox @ Rotation.from_rotvec(AXIS[2] * c).as_matrix()
    p0 = TILT @ ANCHOR[0]
    p1 = p0 + base @ (ANCHOR[1] - ANCHOR[0])
    p2 = p1 + prox @ (ANCHOR[2] - ANCHOR[1])
    vertices = (THUMB - ANCHOR[2]) @ distal.T + p2
    tip = vertices[vertices[:, 1].argmax()]
    axes = [TILT @ AXIS[0], base @ AXIS[1], prox @ AXIS[2]]
    jac_y = np.cross(axes, tip - [p0, p1, p2])[:, 1]
    return tip, jac_y


def opposing_contacts(y):
    # Middle and ring have identical distal geometry. Keep distal orientation
    # fixed while solving for the proximal angle at the requested contact plane.
    pivots = ANCHOR[[6, 8]] @ TILT.T
    vertices = (FINGER - ANCHOR[7]) @ rx(-DISTAL).T
    tip = vertices[vertices[:, 1].argmin()]
    arm = 55.8
    q1 = np.arccos((y - tip[1] - pivots[:, 1]) / arm) + PITCH
    q2 = DISTAL + PITCH - q1
    jac_y = np.column_stack((tip[2] - arm * np.sin(q1 - PITCH), np.full(2, tip[2])))
    return np.column_stack((q1, q2)), jac_y


def grasp(depth):
    tip, jt = thumb_contact()
    face = tip[1] + depth
    fingers, jf = opposing_contacts(face)
    opened, _ = opposing_contacts(face + OPEN_MM)
    thumb_open = THUMB_Q.copy()
    thumb_open[1] -= OPEN_MM / jt[1]

    # Quasistatic preload via K^-1 J^T F. The thumb opposes both fingers.
    # Servo deflection and contact compliance determine the actual load.
    dt = jt * (2 * PRELOAD_N * 0.001) / [17., 17., 9.]
    df = -jf * (PRELOAD_N * 0.001) / [17., 9.]

    def hand(thumb, pair):
        return np.r_[thumb, 0., .60, .66, pair.ravel(), .54, .64]

    offset = np.array([6., tip[1] + depth / 2, tip[2]])
    return (offset, hand(thumb_open, opened), hand(THUMB_Q, fingers),
            hand(THUMB_Q + dt, fingers + df))
