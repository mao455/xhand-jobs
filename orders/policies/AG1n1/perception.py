"""Pose measurements in mm from the two registered colour clouds."""

import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from dataclasses import dataclass


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass
class Box:
    color: str
    xy: np.ndarray
    a: float
    length: float
    width: float
    top: float
    height: float
    noise: float
    n: int


def groups(p):
    if len(p) < 30:
        return
    u = np.rint(p[:, :2]).astype(int)
    u -= u.min(0)
    grid = np.zeros(u.max(0) + 1, np.uint8)
    grid[tuple(u.T)] = 1
    g, count = label(maximum_filter(grid, 5), np.ones((3, 3)))
    ids = g[tuple(u.T)]
    for i in range(1, count + 1):
        a = p[ids == i]
        if len(a) >= 40:
            yield from split(a)


def split(p):
    xy = p[:, :2]
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    s = xy @ axis
    if np.ptp(s) < 54:
        yield p
        return
    n = max(2, round(np.ptp(s) / 39))
    c = np.linspace(s.min(), s.max(), n)[:, None] * axis
    c += xy.mean(0) - (xy.mean(0) @ axis) * axis
    for i in range(12):
        assign = ((xy[:, None, :] - c) ** 2).sum(2).argmin(1)
        for k in range(n):
            if np.any(assign == k):
                x = xy[assign == k]
                c[k] = 0.45 * x.mean(0) + 0.55 * (x.min(0) + x.max(0)) / 2
    for k in range(n):
        r = p[assign == k]
        if len(r) > 50:
            yield r


def fit(p, color, dims, upper, base):
    z = p[:, 2]
    # Estimate a dominant horizontal surface and enumerate allowed cross sections.
    if upper:
        opts = np.unique(np.ravel(dims[:, None] + dims)) + base
    else:
        opts = np.unique(dims) + base
    scores = (abs(z[:, None] - opts) < 1.2).sum(0)
    top = opts[scores.argmax()]
    if scores.max() < 20 or np.quantile(z, 0.95) > top + 4:
        return
    ok = (
        np.where(np.isin(np.round(top - base - dims, 2), np.round(dims, 2)))[0]
        if upper
        else [np.argmin(abs(dims + base - top))]
    )
    if not len(ok):
        return
    xy = p[:, :2]
    angles = np.arange(90) * np.pi / 180
    X = xy @ np.array([np.cos(angles), np.sin(angles)])
    Y = xy @ np.array([-np.sin(angles), np.cos(angles)])
    lo = np.array([X.min(0), Y.min(0)]).T
    hi = np.array([X.max(0), Y.max(0)]).T
    best = None
    for k in ok:
        for lw in (np.delete(dims, k), np.delete(dims, k)[::-1]):
            err = hi - lo - lw - 1.5
            loss = (np.where(err > 0, err, err * 0.55) ** 2).sum(1)
            i = loss.argmin()
            if best is None or loss[i] < best[0]:
                best = (
                    loss[i],
                    rot(angles[i]) @ ((lo[i] + hi[i]) / 2),
                    angles[i],
                    lw,
                    dims[k],
                )
    cost, xy0, a, lw0, h0 = best
    side = z < top - 1.7

    # Fit vertical faces using signed distance. Top samples constrain the footprint.
    # When two dimensions are very close, compare the fits of both assignments.
    def refine(lw):
        def residual(q):
            r = (xy - q[:2]) @ rot(q[2])
            e = (np.abs(r) - lw * 0.5).max(1)
            return np.where(side, e, np.maximum(e, 0))

        fit = least_squares(
            residual, [*xy0, a], loss="soft_l1", f_scale=0.65, max_nfev=12
        )
        return np.minimum(np.abs(fit.fun), 6).mean(), fit.x

    loss, q = refine(lw0)
    lw, h = lw0, h0
    if loss > 0.17 and (len(ok) > 1 or 0 < abs(np.diff(lw0)[0]) <= 6 or loss > 0.35):
        for k in ok:
            for size in (np.delete(dims, k), np.delete(dims, k)[::-1]):
                if (size == lw0).all():
                    continue
                cost, pose = refine(size)
                if cost < loss:
                    loss, q, lw, h = cost, pose, size, dims[k]
    noise = loss + max(0, 140 - scores.max()) * 0.004
    return Box(color, q[:2], q[2], *lw, top, h, noise, len(z))


def source_points(C, src):
    """Reject isolated disparity errors before splitting and clearance checks."""
    p = C.astype(float) * 1000
    p = p[
        (abs(p[:, :2] - src[:2]) < src[2:4] / 2 + 3).all(1)
        & (p[:, 2] > src[4] + 0.3)
        & (p[:, 2] < 105)
    ]
    if len(p) < 4:
        return p[:0]
    support = cKDTree(p).query_ball_point(p, 4.5, return_length=True)
    return p[support >= 4]


def measure(clouds, order):
    dims = np.round(np.array(order["drawings"][0][0][1]) * 1000, 3)
    src = np.asarray(order["bins"]["source"]) * 1000
    out = []
    points = []
    for col, C in clouds.items():
        p = source_points(C, src)
        points.append(p)
        for upper in [True, False]:
            sub = (
                p[p[:, 2] > src[4] + max(dims) + 1.8]
                if upper
                else p[p[:, 2] < src[4] + max(dims) + 1.8]
            )
            for group in groups(sub):
                box = fit(group, col, dims, upper, src[4])
                if box is not None:
                    out.append(box)
    return out, np.concatenate(points)
