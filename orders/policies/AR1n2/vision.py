"""RGBD box pose proposals. Geometry in this module is in millimetres."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class Box:
    color: str
    xy: np.ndarray
    a: float
    L: float
    W: float
    base: float
    top: float
    qual: float


def axes(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def proposals(points, heights):
    """Find thick regions of horizontal returns at possible top heights."""
    origin = np.floor(points[:, :2].min(0))-5
    pix = np.rint(points[:, :2]-origin).astype(int)
    shape = pix.max(0)+6
    for z in heights:
        inside = np.abs(points[:, 2]-z) < 1.05
        if inside.sum() < 40:
            continue
        surf = np.zeros(shape)
        surf[tuple(pix[inside].T)] = 1
        m = ndi.uniform_filter(surf, 11, mode='constant') > .057
        if not m.any():
            continue
        dist = ndi.distance_transform_edt(m)
        peaks = np.argwhere((dist >= 7) & (dist == ndi.maximum_filter(dist, 15)))
        for xy in peaks[np.argsort(-dist[tuple(peaks.T)])]:
            yield xy+origin, z


def match(points, xy, z, L, W, h):
    """Combine top coverage and vertical side evidence for one box size."""
    near = points - [*xy, z]
    near = near[(np.abs(near[:, :2]) < 35).all(1)]
    top = near[abs(near[:, 2]) < 1.25, :2]
    side = near[(near[:, 2] < -2) & (near[:, 2] > -h+1), :2]
    if len(top) < 35:
        return
    cov = np.zeros((72, 72))
    cov[tuple(np.rint(top+36).astype(int).T)] = 1
    cov = np.exp(-.13*ndi.distance_transform_edt(1-cov)**2)
    heat = np.zeros_like(cov)
    np.add.at(heat, tuple(np.rint(side+36).astype(int).T), 1)
    heat = np.minimum(3., ndi.gaussian_filter(heat, .95))

    # Raster queries across the top and along each of the four sides.
    l, w = L/2, W/2
    tx, ty = [u.ravel() for u in np.meshgrid(np.linspace(-l+1, l-1, 10),
                                              np.linspace(-w+1, w-1, 9))]
    sx = np.r_[np.linspace(-l, l, 15), np.linspace(-l, l, 15), np.full(15, l), np.full(15, -l)]
    sy = np.r_[np.full(15, w), np.full(15, -w), np.linspace(-w, w, 15), np.linspace(-w, w, 15)]
    best = None
    for d, angles in [(3, np.arange(0, 180, 6)), (1, np.arange(-6, 7, 2))]:
        delta = np.arange(-2, 3)*d
        x, y, t = [v.reshape(-1, 1) for v in np.meshgrid(delta, delta, np.deg2rad(angles))]
        if best is not None:
            x += best[0]
            y += best[1]
            t += best[2]
        c, s = np.cos(t), np.sin(t)

        def score(img, u, v):
            i = np.rint(x+c*u-s*v+36).astype(np.int32)
            j = np.rint(y+s*u+c*v+36).astype(np.int32)
            return img[i, j].mean(1)

        cover = score(cov, tx, ty)
        wall = score(heat, sx, sy)
        q = cover + .29*wall
        k = q.argmax()
        best = x[k, 0], y[k, 0], t[k, 0]

    # Robust least squares on signed distances to the closest face.
    center = np.array(best[:2], float)
    a = best[2]
    for _ in range(6):
        R = axes(a)
        u, v = ((side-center) @ R).T
        fu, fv = abs(u)-l, abs(v)-w
        b = fu > fv
        e = np.where(b, fu, fv)
        A = np.stack([np.sign(u)*b, np.sign(v)*~b,
                      np.where(b, -v*np.sign(u), u*np.sign(v))], axis=1)
        weights = 1/(1+(e/1.5)**4)
        D = A.T*weights
        step = np.linalg.solve(D @ A + np.diag([6, 6, 400]), D @ e)
        center += R @ step[:2]
        a += step[2]
    return xy+center, (a+np.pi/2) % np.pi-np.pi/2, q[k], cover[k]


def detect(p, color, dims, base=6):
    """Enumerate resting faces and possible supporting blocks, then deduplicate."""
    if len(p) < 40:
        return []
    sizes = sorted(dims, reverse=True)
    heights = {}
    for i, h in enumerate(sizes):
        L, W = sizes[:i]+sizes[i+1:]
        for b in [base]+[base+t for t in sizes]:
            heights.setdefault(b+h, set()).add((L, W, h))

    res = []
    for xy, z in proposals(p, sorted(heights, reverse=True)):
        if any(np.linalg.norm(b.xy-xy) < 16 and z == b.top for b in res):
            continue
        for L, W, h in sorted(heights[z]):
            ans = match(p, xy, z, L, W, h)
            if ans is None:
                continue
            center, a, q, cover = ans
            if cover < .25 or q < .4:
                continue
            dz = abs(p[np.linalg.norm(p[:, :2]-center, axis=1) < 11, 2]-z)
            if len(dz):
                q += .1*np.mean(dz < 1.1)
            res.append(Box(color, center, a, L, W, z-h, z, q))

    out = []
    for b in sorted(res, key=lambda b: -b.qual):
        if not any(np.linalg.norm(b.xy-c.xy) < 24 and abs(b.top-c.top) < 22 for c in out):
            out.append(b)
    return out
