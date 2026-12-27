"""Three-pad pinch geometry and arm paths. Distances in metres."""
from functools import lru_cache

import mujoco as mj
import numpy as np
from robot import Robot, rz, rx, DOWN

PITCH = -.421
R0 = rx(PITCH) @ DOWN
# Palm to virtual tool point, expressed in the zero-yaw grasp frame.
# The tool lies just below the fingertips, not at the object centre.
TOOL = np.array([.006, .046, -.148])


@lru_cache(None)
def ref():
    return Robot()


@lru_cache(None)
def grip(width):
    """Fit pads to the two side faces. Return open, contact and preload data.

    Adapted from the plane-support construction in geometry.planes. The
    thumb is straighter here to reduce interference with the tray and stock.
    """
    r = ref()
    m, d = r.m, r.d
    q = r.home()
    q[:7] = r.ik([.43, -.18, .29], R0, q)
    q[7:] = [1.64, .30, .62, 0, .012, .012, 1.32, .20, 1.29, .23, .012, .012]
    names = ('thumb_rota_link2', 'mid_link2', 'ring_link2')
    gs = [m.geom('right_hand_' + name).id for name in names]
    vs = []
    for i in m.geom_dataid[gs]:
        start = m.mesh_vertadr[i]
        vs.append(m.mesh_vert[start:start + m.mesh_vertnum[i]].astype(float))

    def fit(w):
        desired = TOOL[1] + np.array([-1, 1, 1])*w/2
        for _ in range(5):
            d.qpos[:] = q
            mj.mj_fwdPosition(m, d)
            points = []
            for i, v, sign in zip(gs, vs, [1, -1, -1]):
                U = d.geom_xmat[i].reshape(3, 3)
                vertex = v[(sign * (v @ U[1])).argmax()]
                points.append(U @ vertex + d.geom_xpos[i] - d.xpos[r.idx])
            error = desired - np.array(points)[:, 1]
            q[[8, 13, 15]] += error / [.097, -.087, -.087]
        return q[7:].copy(), np.array(points)

    contact, points = fit(width)
    # Apply Kp^-1 J^T to unit opposing forces, shared by middle and ring.
    dq = np.zeros(12)
    for xyz, joints, weight in zip(points, [[7, 8, 9], [13, 14], [15, 16]], [1., -.5, -.5]):
        for i in joints:
            lever = xyz + d.xpos[r.idx] - d.xanchor[i]
            dq[i-7] = weight * np.cross(d.xaxis[i], lever)[1] / m.actuator_gainprm[i, 0]
    pre, _ = fit(width + .009)
    return TOOL, pre, contact, dq, points


def solve(p, orientation, seed=None):
    r = ref()
    q = r.ik(p, orientation, r.home() if seed is None else seed)
    xyz, R = r.fk(q)
    if np.linalg.norm(xyz - p) > .0001 or np.linalg.norm(R - orientation) > .001:
        raise ValueError('unreachable pose')
    return q


def arm(x, y, z, yaw, seed=None):
    R = rz(yaw)
    return solve(np.array([x, y, z]) - R @ TOOL, R @ R0, seed)


def vertical(x, y, z0, z1, yaw, seed=None):
    path = []
    for z in np.linspace(z0, z1, 9):
        seed = arm(x, y, z, yaw, seed)
        path.append(seed)
    return np.array(path)


def blend(a, b, n):
    u = np.linspace(0, 1, n+1)[1:, None]
    return a + (b-a)*u*u*(3-2*u)


def along(path, h, n):
    """Sample a chain of IK waypoints with cubic easing and a fixed hand."""
    u = blend(np.array([0]), np.array([len(path)-1]), n)
    i = np.minimum(len(path)-2, u.astype(int).ravel())
    return np.c_[path[i] + (u-i[:, None])*(path[i+1]-path[i]), np.tile(h, (n, 1))]


def travel(a, b, n=64):
    # Account for the 1.5 peak/mean speed ratio of the cubic.
    n = max(n, int(max(abs(b[:7]-a[:7]))*36)+1)
    return blend(a, b, n)
