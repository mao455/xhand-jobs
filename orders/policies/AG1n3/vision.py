"""RGB-D box fitting. All coordinates inside this module are in mm."""

import numpy as np
from scipy.ndimage import gaussian_filter


class Box:
    def __init__(self, color, xy, top, dims, yaw, quality):
        self.color, self.xy, self.top = color, xy, top
        self.length, self.w, self.h = dims
        self.yaw = yaw
        self.quality = quality
        self.bottom = top - self.h

    def __repr__(self):
        return "%s %.1f %.1f T%.1f %.0fx%.0f @%.1f %.2f" % (
            self.color,
            *self.xy,
            self.top,
            self.length,
            self.w,
            np.degrees(self.yaw),
            self.quality,
        )


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def colored(obs):
    rgb = obs["rgb"]
    cal = obs["calib"]
    eyes = np.array(cal["eyes_m"]) * 1000.0
    R = np.array(cal["R_world_to_camera"])
    clouds = {}
    for name, j in (("red", 0), ("blue", 2)):
        lead = rgb[:, :, :, j]
        k, v, u = np.where((lead > 166) & (rgb[:, :, :, 1] < 90) & (obs["depth"] > 0))
        z = obs["depth"][k, v, u] * 1000.0
        ray = np.column_stack(
            ((u - cal["cx"]) / cal["fx"], (v - cal["cy"]) / cal["fy"], np.ones(len(u)))
        )
        pts = eyes[k] + np.einsum("ij,ijk->ik", ray, R[k]) * z[:, None]
        clouds[name] = pts, lead[k, v, u] > 218, eyes[k]
    return clouds


def candidates(x, y, theta, delta, angles):
    offset = np.arange(-1, 2) * delta
    return np.array(np.meshgrid(offset + x, offset + y, angles + theta)).reshape(3, -1)


def best_fit(top, side, start, length, w):
    # Sum a soft inside score for horizontal samples and an edge likelihood for sides.
    near = top[((top - start) ** 2).sum(axis=1) < 30**2]
    S = side[((side - start) ** 2).sum(axis=1) < 30**2]
    T = near[:: 1 + len(near) // 360].astype("f")
    S = S[:: 1 + len(S) // 290].astype("f")

    def search(hyp):
        x, y, t = hyp.astype("f")[:, :, None]
        c, s = np.cos(t), np.sin(t)

        def sdf(P):
            dx, dy = P[:, 0] - x, P[:, 1] - y
            return np.maximum(
                np.abs(dx * c + dy * s) - length / 2, np.abs(dy * c - dx * s) - w / 2
            )

        dt = sdf(T)
        score = np.clip(0.5 - dt * 0.67, 0, 1).sum(1) / len(T)
        if len(S):
            ds = sdf(S)
            likelihood = 1.0 / (1.0 + ds * ds * 0.65) - np.clip(-ds * 0.52 - 0.5, 0, 1)
            score += 0.45 * likelihood.sum(1) / max(95, len(S))
        return hyp[:, score.argmax()]

    x, y, t = best = search(candidates(*start, 0, 3.6, np.arange(24) * np.pi / 24))
    for delta, a in [(2.0, 6), (1.0, 4), (0.5, 2), (0.25, 1), (0.125, 0.5)]:
        x, y, t = best = search(candidates(x, y, t, delta, np.radians([-a, 0, a])))
    return best[:2], t


def fit(name, cloud, center, half, dims, base):
    pts, bright, eyes = cloud
    keep = (
        (np.abs(pts[:, :2] - center) < half + 1.5).all(1)
        & (pts[:, 2] > base + 2)
        & (pts[:, 2] < base + 100)
    )
    pts, bright, eyes = pts[keep], bright[keep], eyes[keep]
    h = pts[bright, 2]
    if len(h) < 18:
        return []
    # Horizontal layers in a bin, including stacked boxes.
    zs = np.unique(np.r_[dims, (dims[:, None] + dims).ravel()]) + base
    levels = zs[np.argmin(abs(h[:, None] - zs), axis=1)]
    boxes = []
    for z in np.unique(levels)[::-1]:
        ii = (levels == z) & (abs(h - z) < 1.45)
        if ii.sum() < 22:
            continue
        P, E = pts[bright][ii], eyes[bright][ii]
        top = (
            E[:, :2]
            + (P[:, :2] - E[:, :2]) * ((z - E[:, 2]) / (P[:, 2] - E[:, 2]))[:, None]
        )
        idx = np.argmin(abs(z - base - dims))
        if z - base > max(dims) + 6:
            idx = 2
        length, w = sorted(np.delete(dims, idx), reverse=True)
        H = dims[idx]
        side = pts[(~bright) & (pts[:, 2] > z - H + 1) & (pts[:, 2] < z - 0.5), :2]
        for _ in range(5):
            if len(top) < 22:
                break
            lo = np.min(top, axis=0)
            ij = np.rint((top - lo) / 2).astype(int)
            grid = np.zeros(ij.max(0) + 1)
            np.add.at(grid, (ij[:, 0], ij[:, 1]), 1.0)
            density = gaussian_filter(np.minimum(grid, 2), 4.0, mode="constant")
            start = np.array(np.unravel_index(np.argmax(density), grid.shape)) * 2 + lo
            xy, yaw = best_fit(top, side, start, length, w)
            local = (top - xy) @ axes(yaw)
            mask = (np.abs(local) < np.array([length, w]) / 2 + 1.5).all(1)
            if mask.sum() < 15:
                break
            cells = (
                np.floor((local[mask] / [length, w] + 0.5) * 7).astype(int).clip(0, 6)
            )
            quality = len(np.unique(cells[:, 0] * 7 + cells[:, 1])) / 49.0
            if quality > 0.18:
                boxes.append(Box(name, xy, z, (length, w, H), yaw, quality))
            top = top[~mask]
    return boxes


def perceive(obs, bin_name="source"):
    clouds = colored(obs)
    dims = np.round(np.array(obs["order"]["drawings"][0][0][1]) * 1000.0, 4)
    b = np.array(obs["order"]["bins"][bin_name]) * 1000
    boxes = []
    for color in ["red", "blue"]:
        boxes += fit(color, clouds[color], b[:2], b[2:4] / 2, dims, b[4])
    return boxes, clouds
