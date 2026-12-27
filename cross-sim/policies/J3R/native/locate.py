"""Upright cover localization from public color clouds. No camera IDs needed."""
import numpy as np
from robot import rz


def locate(p, order):
    """Return estimated center XY in metres and long axis in rad, or None.

    Fit in millimetres. The top, bottom and edges are excluded from the
    refinement. The visible faces need not have equal numbers of samples.
    """
    rack = np.array(order["rack"][:2]) * 1000
    points = np.asarray(p, dtype=float) * 1000
    z = (order["rack"][2] + order["cap_center_height"]) * 1000
    half = np.array(order["cap_size"]) * 500
    keep = (abs(points[:, 2] - z) < half[2] + 3) & (abs(points[:, :2] - rack) < 60).all(1)
    points = points[keep]
    if len(points) < 70:
        return None

    # Coarse search over the allowed rack orientations, with 1 degree margin.
    v = points[::max(len(points) // 1200, 1), :2] - rack
    angles = np.deg2rad(np.arange(-27, 28))
    axes = np.array([np.cos(angles), np.sin(angles)])
    x = v @ axes
    y = v @ np.array([-axes[1], axes[0]])
    x0, x1 = np.percentile(x, [.4, 99.6], axis=0)
    y0, y1 = np.percentile(y, [.4, 99.6], axis=0)
    i = np.argmin(x1 - x0 + y1 - y0)
    a = angles[i]
    c = rack + rz(a)[:2, :2] @ np.array([x1[i] + x0[i], y1[i] + y0[i]]) * .5
    v = points[abs(points[:, 2] - z) < half[2] - 2, :2]
    if len(v) < 40:
        return None

    # Robust least squares for signed distances to the four vertical planes.
    # Update center in the cap frame, and orientation about the current center.
    u, w = half[:2]
    for j in range(9):
        rot = rz(a)[:2, :2]
        x, y = ((v - c) @ rot).T
        band = 4 if j < 3 else 2.6
        ix = (abs(y) < w - 2) & (abs(abs(x) - u) < band)
        iy = (abs(x) < u - 2) & (abs(abs(y) - w) < band)
        n = ix.sum()
        A = np.zeros((n + iy.sum(), 3))
        A[:n, 0], A[n:, 1] = 1, 1
        A[:n, 2], A[n:, 2] = -y[ix], x[iy]
        e = np.r_[x[ix] - np.sign(x[ix]) * u, y[iy] - np.sign(y[iy]) * w]
        weight = 1 / np.maximum(1, abs(e) / .9)
        delta = np.linalg.solve(A.T @ (A * weight[:, None]) + np.diag([.05, .05, 3]),
                                A.T @ (weight * e))
        c += rot @ delta[:2]
        a += delta[2]
        if np.linalg.norm(delta) < .0001:
            break
    if len(e) < .45 * len(v) or abs(a) > np.deg2rad(29) or max(abs(c - rack)) > 12:
        return None
    return np.clip(c, rack - 10, rack + 10) * .001, float(np.clip(a, -np.deg2rad(26), np.deg2rad(26)))


def stationary_pose(cloud, order, old):
    """Conservative retry gate for an empty hand above the original support.

    Require visible top and bottom edges, tight agreement with the upright
    shape, and a position consistent with the original support. The old cap
    can be aligned with either lock or entry after an unsuccessful lift.
    """
    origin = np.array(order["socket" if old else "rack"])
    z = origin[2] + order["cap_center_height"]
    half = np.array(order["cap_size"]) / 2
    if len(cloud) < 150:
        return None
    low, high = np.percentile(cloud[:, 2] - z, [2, 98])
    if max(abs(low + half[2]), abs(high - half[2])) > .003:
        return None
    local = dict(order, rack=[0., 0., 0.])
    for heading in ([order["lock"], order["entry"]] if old else [0.]):
        pts = (cloud - origin) @ rz(heading)
        fit = locate(pts, local)
        if fit is None:
            continue
        xy, a = fit
        if old and (abs(a) > .12 or np.linalg.norm(xy) > .003):
            continue
        sides = pts[abs(pts[:, 2] - order["cap_center_height"]) < half[2] - .003, :2]
        distances = np.max(abs((sides - xy) @ rz(a)[:2, :2]) - half[:2], axis=1)
        if len(sides) > 80 and np.percentile(abs(distances), 90) < .0019:
            return np.r_[origin[:2] + rz(heading)[:2, :2] @ xy, origin[2], heading + a]
    return None
