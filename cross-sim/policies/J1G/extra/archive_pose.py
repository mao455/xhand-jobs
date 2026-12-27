"""Measure the colour-coded box in the rack, then again above the rack. SI units."""
from typing import NamedTuple
import numpy as np
from robot import rz


class Book(NamedTuple):
    xy: np.ndarray
    width: float
    yaw: float
    length: float
    height: float


def measure(points, rack):
    """Fit two cover lines above the neighbours and the optional spine."""
    if len(points) < 200:
        return None
    a = np.asarray(points, float)
    h = np.quantile(a[:, 2], .95)
    if not .144 < h < .163:
        return None
    top = a[a[:, 2] > h - .0015, 2]
    h = np.median(top)
    a = a[(a[:, 2] > .096) & (a[:, 2] < h - .003), :2] - rack
    yaw = 0.
    for _ in range(3):
        axes = rz(yaw)[:2, :2]
        x, y = (a @ axes).T
        sides = []
        for sign in (-1, 1):
            mask = (abs(x) < .026) & (sign*y > 0)
            if mask.sum() < 40:
                return None
            mask &= abs(y - np.median(y[mask])) < .003
            if mask.sum() < 30 or np.std(x[mask]) < .006:
                return None
            sides.append(np.polyfit(x[mask], y[mask], 1))
        slope, cy = np.mean(sides, axis=0)
        width = sides[1][1] - sides[0][1]
        ends = []
        for sign in (-1, 1):
            mask = (sign*x > .021) & (abs(y - cy - x*slope) < .012)
            if mask.sum() < 15:
                return None
            ends.append(np.median(x[mask]))
        cx = np.mean(ends)
        center = rack + axes @ [cx, cy + slope*cx]
        yaw += np.arctan(slope)
    length = ends[1] - ends[0]
    if (.032 < width < .043 and .067 < length < .091 and abs(yaw) < .16
            and np.all(abs(center-rack) < [.014, .010])):
        return Book(center, width, yaw, length, h)
    return None


def hand_pose(points, book, expected):
    """Estimate book centre and local axes during a stationary hold.

    Fit the two y planes jointly and the positive x end separately. The
    negative x end may have a spine. The top is often hidden by the palm.
    """
    if len(points) < 350:
        return None
    p = np.asarray(points, float) - expected
    x, y, z = p.T
    w, l, h = book.width, book.length, book.height
    central = (abs(x) < l/2 - .011) & (z > -.070) & (z < .032)
    if min(np.sum(central & (sign*y > .005)) for sign in [-1, 1]) < 60:
        return None
    u = p[central]
    a, b, c, d = u[:, 0], u[:, 1], u[:, 2], np.sign(u[:, 1])
    mat = np.column_stack([a, c, np.ones(len(u)), d])
    mask = abs(b) > .002
    for _ in range(3):
        if mask.sum() < 140:
            return None
        k, r, y0, half = np.linalg.lstsq(mat[mask], b[mask], rcond=None)[0]
        mask = abs(b - (k*a + r*c + y0 + half*d)) < .0025
    if abs(half - w/2) > .002 or abs(k) > .12 or abs(r) > .19:
        return None
    right = ((abs(y - (k*x + r*z + y0)) < w/2 - .004) &
             (x > l/2 - .014) & (z > -.067) & (z < .043))
    if right.sum() < 40 or np.std(z[right]) < .011:
        return None
    pitch = np.polyfit(z[right], x[right] + k*y[right], 1)[0]
    if abs(pitch) > .15:
        return None
    ey = np.array([-k, 1., -r])
    ez = np.cross([1., k, -pitch], ey)
    ey /= np.linalg.norm(ey)
    ez /= np.linalg.norm(ez)
    axes = np.column_stack([np.cross(ey, ez), ey, ez])
    ex = np.median(p[right] @ axes[:, 0]) - l/2
    dy = y0 * ey[1]
    dz = np.quantile(p @ ez, .002) + h/2 - .0005
    if not (abs(ex) < .012 and abs(dy) < .016 and -.031 < dz < .006):
        return None
    return expected + axes @ [ex, dy, dz], axes
