"""Reconstruct cuboids from the registered depth, instance and colour streams."""

from dataclasses import dataclass
from itertools import permutations
import numpy as np
from robot import rz


@dataclass
class Part:
    key: int
    color: str
    p: np.ndarray
    size: np.ndarray
    yaw: float
    quality: float
    peak: np.ndarray | None = None

    @property
    def top(self):
        return self.p[2] + self.size[2] / 2


def box(key, color, p, normals, dims, base):
    # A settled block may rest on any of the six faces. Recover the
    # horizontal axes from vertical patches, invariant under quarter turns.
    side = normals[abs(normals[:, 2]) < 0.025]
    if len(side) >= 3:
        z = (side[:, 0] + 1j * side[:, 1]) ** 4
        t = np.angle(z.sum())
        good = z[abs(z - np.exp(1j * t)) < 0.18]
        yaw = np.angle(good.sum()) * 0.25 if len(good) else t * 0.25
    else:
        angles = np.arange(-90, 90) * np.pi / 360
        u = np.cos(angles)
        v = np.sin(angles)
        area = np.ptp(p[:, :2] @ np.array([u, v]), axis=0) * np.ptp(
            p[:, :2] @ np.array([-v, u]), axis=0
        )
        yaw = angles[np.argmin(area)]
    R = rz(yaw)
    pts = p @ R
    a, b = pts.min(0), pts.max(0)
    span = b - a
    # Surface patches pin down visible planes much more accurately than
    # the silhouette. Do not under-estimate height on partially hidden sides.
    left = np.sum(pts < a + 0.000045, axis=0) >= max(5, 0.018 * len(p))
    right = np.sum(pts > b - 0.000045, axis=0) >= max(5, 0.018 * len(p))
    err = span - dims
    score = (
        err**2 * np.where(err > 0.0001, 16.0, np.where(left & right, 8.0, 1.0))
    ).sum(1)
    floor = b[2] - dims[:, 2] - base
    score += np.minimum(floor**2, 0.000008) * 2
    size = dims[np.argmin(score)]
    pos = (a + b) / 2
    pos = np.where(
        left & ~right, a + size / 2, np.where(right & ~left, b - size / 2, pos)
    )
    pos[2] = b[2] - size[2] / 2
    quality = min(1.0, len(p) / 240) * np.exp(-np.linalg.norm(span - size) * 65)
    # Use the high edge for re-seating an inclined part. A visible
    # horizontal top gives a tight cluster of samples at the same z.
    peak = None
    if not right[2] and len(p) > 35:
        region = p[p[:, 2] > b[2] - 0.0018]
        peak = region[:, :2].mean(0)
    return Part(int(key), color, R @ pos, size, yaw, quality, peak)


def see(o):
    rgb = o["rgb"]
    if rgb is None:
        return []
    c = o["calib"]
    ids = o["mask"]
    z = o["ideal"]
    red = rgb[:, :, :, 0].astype("i") - rgb[:, :, :, 2]
    i, y, x = np.nonzero((abs(red) > 65) & (ids != 0) & (z > 0))
    if not len(i):
        return []
    ray = np.column_stack(
        [(x - c["cx"]) / c["fx"], (y - c["cy"]) / c["fy"], np.ones(len(i))]
    )
    dirs = np.einsum("ij,ijk->ik", ray, np.asarray(c["R_world_to_camera"])[i])
    p = np.asarray(c["eyes_m"])[i] + dirs * z[i, y, x, None]
    labels = ids[i, y, x]
    # Adjacent rays on a common face give its normal.
    lookup = np.full(ids.shape, -1, "i")
    lookup[i, y, x] = np.arange(len(x))
    dx = lookup[i, y, np.minimum(x + 1, ids.shape[2] - 1)]
    dy = lookup[i, np.minimum(y + 1, ids.shape[1] - 1), x]
    n = np.cross(p[dx] - p, p[dy] - p)
    nl = np.linalg.norm(n, axis=1)
    ok = (
        (dx >= 0)
        & (dy >= 0)
        & (labels[dx] == labels)
        & (labels[dy] == labels)
        & (nl > 1.0e-8)
    )
    n[ok] /= nl[ok, None]
    order = o["order"]
    dims = {}
    for color, drawing in zip(order["colors"], order["drawings"]):
        dims.setdefault(color, []).extend(permutations(drawing[0][1]))
    dims = {
        color: np.array(list(dict.fromkeys(options))) for color, options in dims.items()
    }
    out = []
    for k in np.unique(labels):
        take = labels == k
        if take.sum() < 8:
            continue
        color = "red" if red[i[take], y[take], x[take]].mean() > 0 else "blue"
        base = order["bins"]["source" if p[take, 1].mean() < 0 else color][4]
        out.append(box(k, color, p[take], n[take & ok], dims[color], base))
    return out
