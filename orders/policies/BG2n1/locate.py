"""Upright scoop localization from two simultaneous calibrated views."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError


def points(o, color):
    c = o['calib']
    rgb = o['rgb']
    channel = {'red': 0, 'green': 1, 'blue': 2}[color]
    # The printed color is saturated while the arm, hand and fixtures are gray.
    sel = (rgb[..., channel] > 130) & (rgb[..., (channel+1)%3] < 90) & (o['ideal'] > 0)
    result = []
    for k in (0, 1):
        y, x = np.nonzero(sel[k])
        depth = o['ideal'][k, y, x]
        rays = np.column_stack(((x-c['cx'])/c['fx'], (y-c['cy'])/c['fy'], np.ones(len(x))))
        result.append((rays * depth[:, None]) @ c['R_world_to_camera'][k] + c['eyes_m'][k])
    return np.vstack(result)


def locate(o, color):
    p = points(o, color)
    order = o['order']
    drawing = order['drawings'][order['colors'].index(color)]
    handle, size = drawing[-1]
    half_length = handle[0] + size[0]*.5
    if len(p) < 100:
        return None
    xy = p[:, :2]
    try:
        hull = xy[ConvexHull(xy).vertices]
    except QhullError:
        return None
    # Enclosing rectangles with one edge on the convex hull.
    edges = np.roll(hull, 1, axis=0) - hull
    axes = edges / np.linalg.norm(edges, axis=1, keepdims=True)
    orth = axes[:, ::-1] * [-1, 1]
    dx = np.ptp(hull @ axes.T, axis=0)
    dy = np.ptp(hull @ orth.T, axis=0)
    k = np.argmin(dx*dy)
    u = (axes if dx[k] > dy[k] else orth)[k]
    v = u[::-1] * [-1, 1]
    x, y = xy @ u, xy @ v
    if abs(np.ptp(x)-2*half_length) > .009 or abs(np.ptp(y)-drawing[0][1][1]) > .009:
        return None
    mid = (x.min() + x.max()) * .5
    # Broad end is the blade, positive x points toward the handle.
    if np.ptp(y[x < mid-.02]) < np.ptp(y[x > mid+.02]):
        u, v = -u, -v
        x, y, mid = -x, -y, -mid
    z = np.quantile(p[:, 2], .98) - size[2]*.5
    # The two handle sides translated inward by half the width should give
    # the same line. Only use pixels away from the top, bottom and ends.
    center = (y.min() + y.max()) * .5
    direction = u
    sides = (x > mid+.003) & (x < mid+half_length-.004) & (abs(p[:, 2]-z) < size[2]*.46)
    if sides.sum() > 12:
        xx = x[sides] - mid
        yy = y[sides] - np.sign(y[sides]-center) * size[1]*.5
        a, b = np.linalg.lstsq(np.column_stack((xx, np.ones(len(xx)))), yy, rcond=None)[0]
        if abs(a) < .06 and abs(b-center) < .005:
            center = b
            direction = u + a*v
    return np.r_[u*mid + v*center, z], np.arctan2(direction[1], direction[0])
