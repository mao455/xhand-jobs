"""Estimate horizontal top faces and fit stock rectangles. Internal spatial unit mm."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass
class Part:
    col: str
    xy: np.ndarray
    size: np.ndarray
    yaw: float
    top: float
    score: float


angles = np.deg2rad(np.arange(-90, 90, 2.0))
directions = np.array([np.cos(angles), np.sin(angles)])
directions = np.column_stack((directions, directions[::-1] * np.array([[-1], [1]])))


def fit(v, center, sz, h):
    # Vertical sides have a sharp peak in a 1-D projection along their normal.
    xy = v[:, :2] - center
    dz = v[:, 2] - h
    near = (xy**2).sum(1) < (np.linalg.norm(sz[:2]) / 2 + 6) ** 2
    side = xy[near & (dz < -2.2) & (dz > -sz[2] + 1)]
    top = xy[near & (abs(dz) < 1.2)]
    if len(top) < 23:
        return None
    # Batch 90 angles and two orthogonal axes into one histogram.
    # The 80 mm window covers the neighbourhood of a single peak.
    base = np.arange(180) * 80 + 40

    def hist(x):
        return np.bincount(
            (np.rint(x @ directions).astype(int) + base).ravel(), minlength=180 * 80
        ).reshape(2, 90, 80)

    st = hist(side)
    sm = (st[..., 1:-1] * 2 + st[..., 2:] + st[..., :-2]) * 0.5
    nt = hist(top).cumsum(-1)
    ys = np.arange(-10, 11)
    lo = (ys + 40) - (sz[:2, None] / 2).astype(int)
    hi = (ys + 40) + (sz[:2, None] / 2).astype(int)
    axis = np.arange(2)[:, None, None]
    ang = np.arange(90)[None, :, None]
    val = sm[axis, ang, lo[:, None] - 1] + sm[axis, ang, hi[:, None] - 1]
    val += 0.88 * (nt[axis, ang, hi[:, None]] - nt[axis, ang, lo[:, None] - 1])
    val -= 0.2 * ys**2
    i = val.max(2).sum(0).argmax()
    a = angles[i]
    c = center + rot(a) @ ys[val[:, i].argmax(1)]
    # Refine using up to four iterations of robust point to plane alignment.
    half = sz[:2] * 0.5
    for k in range(4):
        R = rot(a)
        p = (side + center - c) @ R
        diff = abs(p) - half
        dim = diff.argmax(1)
        ind = np.arange(len(p))
        e = diff[ind, dim]
        use = abs(e) < (2.5 if k == 0 else 1.65)
        if use.sum() < 22:
            break
        J = np.zeros((len(e), 3))
        J[ind, dim] = -1.0
        J[:, 2] = np.where(dim == 0, p[:, 1], -p[:, 0])
        step = np.linalg.lstsq(J[use], -(e * np.sign(p[ind, dim]))[use], rcond=0.01)[0]
        c += R @ np.clip(step[:2], -1, 1)
        a += np.clip(step[2], -0.035, 0.035)
    R = rot(a)
    e = (abs((side + center - c) @ R) - half).max(1)
    tp = (top + center - c) @ R
    tmask = (abs(tp) - half).max(1) <= 1.4
    n = tmask.sum()
    if n < 20:
        return None
    frac = np.mean(abs(e[e < 1.6]) < 1.6) if (e < 1.6).any() else 0.0
    spread = np.std(tp[tmask], axis=0) / (sz[:2] / 3.46)
    score = (
        min(n / 235, 1) * np.clip(spread.min(), 0, 1)
        + 0.8 * frac
        + min((abs(e) < 1.6).sum() / 800, 0.4)
    )
    return c, a, score, n


def detect(clouds, order):
    # Work in the source bin, with a small lip allowance for sensing noise.
    base = np.array(order["bins"]["source"]) * 1000
    sizes = np.rint(np.array(order["drawings"][0][0][1]) * 1000)
    out = []
    clean = {}
    for col in ("red", "blue"):
        v = np.asarray(clouds[col], dtype=float) * 1000
        v = v[
            (abs(v[:, :2] - base[:2]) <= base[2:4] * 0.5 + 4).all(1)
            & (v[:, 2] > 4)
            & (v[:, 2] < 140)
        ]
        clean[col] = v
        if len(v) < 55:
            continue
        # The face currently up can be any of the three dimensions.
        peaks = []
        for z in sorted(set(sizes)):
            sz = np.r_[np.sort(np.delete(sizes, list(sizes).index(z)))[::-1], z]
            for floor in [base[4], base[4] + sizes[-1]]:
                h = floor + z
                mask = abs(v[:, 2] - h) < 1.2
                if mask.sum() < 25:
                    continue
                xy = v[mask, :2] - base[:2]
                im = np.zeros((145, 120))
                idx = np.rint(xy * 0.5 + [72, 60]).astype(int)
                np.add.at(im, (idx[:, 0], idx[:, 1]), 1)
                im = gaussian_filter(im, 5.0)
                peaks_at = np.argwhere(
                    (im == maximum_filter(im, size=13)) & (im > 0.145)
                )
                for i, j in peaks_at:
                    peaks.append(
                        (im[i, j], base[:2] + ([i, j] - np.array([72, 60])) * 2, sz, h)
                    )
        seen = []
        for value, center, sz, h in sorted(peaks, key=lambda p: -p[0]):
            if any(
                abs(h - z) < 12 and np.linalg.norm(center - c) < 19 for c, z in seen
            ):
                continue
            res = fit(v, center, sz, h)
            if res is None:
                continue
            c, a, score, n = res
            if score < 0.82 or n < 43:
                continue
            if any(abs(h - z) < 12 and np.linalg.norm(c - x) < 22 for x, z in seen):
                continue
            seen.append((c, h))
            out.append(Part(col, c, sz, a, h, score))
    return out, clean
