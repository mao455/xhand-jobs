"""Kinematic wrist solver with the fixed adapter and palm folded into the last frame."""
import numpy as np
from chain_data import LINKS, HOME

REG = 1e-6 * np.eye(6)

def kinematics(q):
    # T_i = T_parent @ fixed_i @ Rz(q_i). Store axes in the world frame.
    c, s = np.cos(q[:7]), np.sin(q[:7])
    local = LINKS.copy()
    x, y = LINKS[:7, :3, 0], LINKS[:7, :3, 1]
    local[:7, :3, 0] = c[:, None]*x + s[:, None]*y
    local[:7, :3, 1] = c[:, None]*y - s[:, None]*x
    for i in range(1, 8):
        local[i] = local[i-1] @ local[i]
    return local

def ik(position, rotation, seed):
    # Damped right pseudoinverse, initialized on the preceding point's branch.
    q = seed[:7].copy()
    for _ in range(12):
        frames = kinematics(q)
        p = frames[-1, :3, 3]
        R = rotation @ frames[-1, :3, :3].T
        skew = (R - R.T) * .5
        e = np.array([*(position-p), skew[2, 1], skew[0, 2], skew[1, 0]])
        if e @ e < 1e-18:
            return q
        axes = frames[:7, :3, 2]
        v = np.cross(axes, p - frames[:7, :3, 3])
        J = np.vstack((v.T, axes.T))
        dq = J.T @ np.linalg.solve(J @ J.T + REG, e)
        q += dq / max(1., np.max(np.abs(dq))/.25)
    raise ValueError('palm pose outside path')
