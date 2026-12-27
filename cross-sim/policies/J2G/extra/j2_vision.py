"""J2 upright stock estimation from labelled world clouds. Fit in mm."""
import numpy as np
from dataclasses import dataclass

SIZES = np.array([[40., 31.], [42., 32.], [44., 34.]])
GRID = np.array([[(i % 4 - 1.5)*61, (i // 4 - .5)*126] for i in range(8)])


@dataclass
class Stock:
    color: str
    slot: int
    xy: np.ndarray
    yaw: float
    size: np.ndarray
    support: int


def sides(points, centre, half, yaw):
    """Trim the corners. A face needs support away from its edges."""
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    x, y = ((points - centre) @ rot).T
    faces = []
    for u, v, r, w in ((x, -y, *half), (y, x, *half[::-1])):
        ok = np.abs(v) < w - 2.5
        for sign in (-1, 1):
            use = ok & (np.abs(u - sign*r) < 4.)
            faces.append((v[use], u[use]))
    return rot, faces


def estimate(color, cloud, origin, known=None):
    """Estimate the box pose using opposing face means and a common slope.

    Missing faces are allowed in the pose fit once batch dimensions are known.
    """
    p = np.asarray(cloud, float)*1000
    p = p[(p[:, 2] > 10.) & (p[:, 2] < 67.), :2]
    if len(p) < 80:
        return None
    nominal = GRID + origin*1000
    bounds = np.quantile(p, [.01, .99], axis=0)
    centre = bounds.mean(0)
    slot = np.linalg.norm(nominal - centre, axis=1).argmin()
    if np.max(np.abs(nominal[slot] - centre)) > 25:
        return None
    centre = np.clip(centre, nominal[slot]-5., nominal[slot]+5.)
    size = np.array([42., 32.]) if known is None else known
    yaw = 0.
    for it in range(3):
        rot, faces = sides(p, centre, size/2, yaw)
        numerator, denominator = 0., 0.
        offsets, weights = [], []
        for v, u in faces:
            if len(u) < 12:
                offsets.append(0.)
                weights.append(0)
                continue
            keep = np.abs(u-u.mean()) < (2.6 if it == 0 else 1.9)
            u, v = u[keep], v[keep]
            dv = v-v.mean()
            numerator += (u-u.mean()) @ dv
            denominator += dv @ dv
            offsets.append(u.mean())
            weights.append(len(u))
        if denominator < 1000:
            return None
        yaw = float(np.clip(yaw + numerator/denominator, -.05, .05))
        w = np.reshape(weights, (2, 2))
        h = np.reshape(offsets, (2, 2))
        if np.min(w.sum(1)) < 15:
            return None
        if known is None:
            width = h[:, 1] - h[:, 0]
            full = np.min(w, axis=1) > 0
            if not full.any():
                return None
            size = SIZES[np.sum((SIZES[:, full] - width[full])**2, axis=1).argmin()]
        errors = h - size[:, None]*np.array([-.5, .5])
        centre += rot @ ((errors*w).sum(1)/w.sum(1))
    if np.max(np.abs(nominal[slot]-centre)) > 7.:
        return None
    return Stock(color, int(slot), centre*.001, yaw, size, min(weights))


def inventory(order, clouds):
    origin = np.array(order['stations'][0])
    fits = [estimate(k, clouds[k], origin) for k in order['parts']]
    keep = [v for v in fits if v is not None]
    size = None
    if len(keep) < 4:
        # With one obstructed camera the opposing vertical faces can be
        # entirely missing. Each stem has a flat shoulder around its cap.
        # The three shoulder heights above the table identify the lot.
        z = np.concatenate([clouds[k][:, 2] for k in order['parts']])*1000
        scores = np.array([np.count_nonzero(abs(z-h) < .6)
                           for h in (71., 73., 75.)])
        if scores.max() >= 65 and scores.max() > 1.6*np.median(scores):
            size = SIZES[scores.argmax()]
    if size is None:
        if not keep:
            return {}, None
        widths = np.array([v.size[1] for v in keep])
        size = SIZES[(np.abs(SIZES[:, 1]-np.median(widths))).argmin()]
    found = {}
    for k, v in zip(order['parts'], fits):
        if v is None or v.size[1] != size[1]:
            v = estimate(k, clouds[k], origin, size)
        if v and (v.slot not in found or found[v.slot].support < v.support):
            found[v.slot] = v
    return found, size
