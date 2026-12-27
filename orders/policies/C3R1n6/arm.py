"""Calibrated xArm7 forward kinematics and local damped IK (SI units)."""
import numpy as np
from scipy.spatial.transform import Rotation

# Home world axes, anchor positions (last row is the palm) and palm frame.
# Extracted once from the calibrated empty robot geometry at joint.csv home.
from local_kinematics import axes, home, points, rot0  # Supplied separately for this simulation.
down = np.array([
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, -1.0, 0.0],
])
seg = np.diff(points, axis=0)


def rot(a):
    return Rotation.from_rotvec(a).as_matrix()


def fk(q):
    """Palm position, orientation, geometric Jacobian in world coordinates."""
    R = np.eye(3)
    x = points[0].copy()
    p = np.empty_like(axes)
    w = np.empty_like(axes)
    rotations = rot((q[:7] - home)[:, None] * axes)
    for i, r in enumerate(rotations):
        p[i] = x
        w[i] = R @ axes[i]
        R = R @ r
        x += R @ seg[i]
    return x, R @ rot0, np.vstack([np.cross(w, x - p).T, w.T])


def ik(x, R, seed):
    """Warm start at the previous command to stay on one solution branch."""
    q = seed[:7].copy()
    for _ in range(16):
        y, U, J = fk(q)
        e = np.concatenate([x - y, Rotation.from_matrix(R @ U.T).as_rotvec()])
        if e @ e < 1e-16:
            break
        step = J.T @ np.linalg.solve(J @ J.T + 1.e-7 * np.eye(6), e)
        q += step / max(1., np.max(abs(step)) / .2)
    return q
