"""J3 horizontal pose estimation from delayed world-frame cap points, SI units."""
import numpy as np
from robot import rz

# Include one sample beyond each end of the specified yaw interval.
ANGLES = np.deg2rad(np.arange(-28, 29, 2))
AXES = np.vstack((np.c_[np.cos(ANGLES), np.sin(ANGLES)],
                  np.c_[-np.sin(ANGLES), np.cos(ANGLES)]))


def region(points, anchor, order):
    """Return horizontal coordinates about the support and a mid-height mask."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 150:
        return None
    mid = anchor[2] + order['cap_center_height']
    delta = p[:, :2] - anchor[:2]
    keep = ((delta * delta).sum(axis=1) < .061**2) & (abs(p[:, 2]-mid) < .031)
    if keep.sum() < 150:
        return None
    return delta[keep], abs(p[keep, 2]-mid) < .021


def offset_xy(points, order):
    """Estimate common horizontal camera bias from the old cap before motion."""
    cloud = region(points, order['socket'], order)
    if cloud is None:
        return np.zeros(2)
    xy, mask = cloud
    axes = rz(order['lock'])[:2, :2]
    uv = xy @ axes
    half = .5*np.array(order['cap_size'][:2])
    b = np.zeros(2)
    for j in range(2):
        sel = mask & (abs(uv[:, 1-j]) < half[1-j]-.005)
        v = uv[sel, j]
        e = v - np.sign(v)*half[j]
        e = e[abs(e) < .004]
        if len(e) >= 12:
            b[j] = np.median(e)
        else:
            # End-on observation of a side. Use only a well supported span.
            lo, hi = np.quantile(uv[:, j], [.004, .996])
            if abs(hi-lo-2*half[j]) < .0015 and len(uv) >= 650:
                b[j] = (lo+hi)*.5
    if not .00032 <= np.linalg.norm(b) <= .0027:
        return np.zeros(2)
    return axes @ b


def locate(points, order):
    """Fit the upright replacement. Trim projections, then refine on side planes."""
    cloud = region(points, order['rack'], order)
    if cloud is None:
        return None
    xy, mask = cloud
    half = .5*np.array(order['cap_size'][:2])
    sample = xy[::max(1, len(xy)//1200)]
    k = max(2, round(.012*len(sample)))
    proj = AXES @ sample.T
    proj.partition((k, len(sample)-k-1), axis=1)
    lo, hi = proj[:, k].reshape(2, -1), proj[:, -k-1].reshape(2, -1)
    spans = hi-lo
    j = spans.prod(axis=0).argmin()
    if max(abs(spans[:, j]-2*half)) > .008:
        return None
    yaw = ANGLES[j]
    c = rz(yaw)[:2, :2] @ ((hi[:, j]+lo[:, j])/2)
    sides = xy[mask]
    # Eliminate independent normal translations in each least-squares update.
    for _ in range(5):
        axes = rz(yaw)[:2, :2]
        x, y = ((sides-c) @ axes).T
        ix = (abs(y) < half[1]-.003) & (abs(abs(x)-half[0]) < .003)
        iy = (abs(x) < half[0]-.003) & (abs(abs(y)-half[1]) < .003)
        if ix.sum()+iy.sum() < max(30, len(sides)*.45):
            return None
        moments = []
        for v, t, h in ((x[ix], -y[ix], half[0]), (y[iy], x[iy], half[1])):
            if len(v) < 12:
                moments.append((0., 0., 0., 0.))
                continue
            delta = v-np.sign(v)*h
            a = t-t.mean()
            moments.append((delta.mean(), t.mean(), delta@a, a@a))
        dx, tx, sx, qx = moments[0]
        dy, ty, sy, qy = moments[1]
        da = (sx+sy)/max(qx+qy, 1e-6)
        move = np.array([dx-da*tx, dy-da*ty])
        c += axes @ move
        yaw += da
        if abs(da) < .00002 and max(abs(move)) < .000002:
            break
    if np.max(abs(c)) > .013 or abs(yaw) > .49:
        return None
    return np.r_[c+order['rack'][:2], yaw]
