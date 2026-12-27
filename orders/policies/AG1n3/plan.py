"""Feasibility scoring and rearrangement in millimetres."""

from vision import axes
from pathlib import Path
import numpy as np

with np.load(Path(__file__).resolve().parent / "bundle/hand.npz") as f:
    hulls = {int(k): f[k].astype(float) for k in f}


def clearance(P, B, target, binval):
    # P is a set of points on the fingers in world mm.
    P = P[P[:, 2] < max(76, binval[4] + binval[5] + 4)]
    bound = np.asarray(binval[2:4]) * 0.5
    edge = bound - abs(P[:, :2] - binval[:2])
    wall = np.maximum(edge.min(1), P[:, 2] - binval[4] - binval[5]).min()
    closest = 80.0
    for b in B:
        if b is target or b.quality < 0.28 or np.linalg.norm(b.xy - target.xy) > 142:
            continue
        # A weak duplicate on a nearby height plane is usually depth scatter.
        # Unexplained measurements are screened independently below.
        if (
            b.color == target.color
            and b.quality < 0.60
            and abs(b.top - target.top) < 5
            and np.linalg.norm(b.xy - target.xy) < 18
        ):
            continue
        uv = abs((P[:, :2] - b.xy) @ axes(b.yaw))
        dist = np.maximum(
            np.maximum(uv[:, 0] - b.length / 2, uv[:, 1] - b.w / 2), P[:, 2] - b.top
        )
        closest = min(closest, dist.min())
    return wall, closest


def choices(B, binval, obstacles=None):
    for b in B:
        if b.quality < 0.7:
            continue
        for i in range(4):
            yaw = (b.yaw + i * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            w = b.length if i % 2 else b.w
            A = axes(yaw)
            height = max(b.top - 10.0, b.bottom + 17.5)
            cloud = hulls[2 * round((w + 8) / 2)]
            P = np.empty_like(cloud)
            P[:, :2] = cloud[:, :2] @ A.T + b.xy
            P[:, 2] = cloud[:, 2] + height
            wall, other = clearance(P, B, b, binval)
            if obstacles is not None:
                other = min(other, obstacles.clearance(P) - 1.5)
            yield b, yaw, w, height, wall, other


def suggest_slide(B, binval, needed, history, obstacles):
    best = -np.inf
    result = None
    angles = np.arange(24) * np.pi / 12
    dirs = np.c_[np.cos(angles), np.sin(angles)]
    for b in B:
        if b.quality < 0.68 or b.bottom > 10:
            continue
        xy = b.xy - binval[:2]
        # prefer opening a clear space around a requested block
        priority = 10 if b.color in needed else 0
        D = dirs * 38
        s = np.zeros(len(dirs))
        travel = np.full(len(dirs), 100.0)
        for ratio in [0.35, 0.7, 1.0]:
            pts = xy + ratio * D
            wall = (binval[2:4] / 2 - abs(pts)).min(axis=1)
            free = np.full(len(dirs), 95.0)
            for c in B:
                if c is b or c.quality < 0.35:
                    continue
                free = np.minimum(free, np.linalg.norm(pts + binval[:2] - c.xy, axis=1))
            travel = np.minimum(travel, np.minimum(wall - 26, free - 40))
            s += np.minimum(wall, 59) * 0.44 + np.minimum(free, 85) * 0.28
        s += np.minimum(0, travel) * 5 + priority
        s += max(0, 48 - (binval[2:4] / 2 - abs(xy)).min()) * 0.9
        for p, v in history[-4:]:
            if np.linalg.norm(p - b.xy) < 15:
                s -= 12 + 18 * (dirs @ v)
        # Keep the moving middle fingertip clear of taller neighbours.
        for ratio in [-0.185, 0.1, 0.35, 0.6, 0.8]:
            r = xy + ratio * D
            blocked = (binval[2:4] / 2 - abs(r)).min(1) < 14
            blocked |= obstacles.heights(r + binval[:2]) > b.top + 2
            s[blocked] = -np.inf
        if len(history) >= 3:
            # Do not cycle by repeatedly sliding one accessible part back and
            # forth while another color is needed or the layout stays crowded.
            for p, v in history[-3:]:
                if np.linalg.norm(p + v * 27 - b.xy) < 18:
                    s -= 23
        ix = s.argmax()
        if s[ix] > best:
            best = s[ix]
            result = b, dirs[ix]
    return result


class Obstacles:
    """Account for tilted pieces and parts of occluded boxes not fitted by vision."""

    def __init__(self, clouds, boxes, binval):
        from scipy.ndimage import maximum_filter

        self.base = binval[:2] - 160.0
        residual = []
        allpts = []
        for name, (p, _, _) in clouds.items():
            inside = (abs(p[:, :2] - binval[:2]) < binval[2:4] * 0.5 + 2).all(1)
            p = p[inside & (p[:, 2] > 10.0) & (p[:, 2] < 95.0)]
            allpts.append(p)
            for b in boxes:
                if b.color != name or b.quality < 0.68:
                    continue
                fit = (
                    abs((p[:, :2] - b.xy) @ axes(b.yaw))
                    < [b.length / 2 + 2.6, b.w / 2 + 2.6]
                ).all(1)
                fit &= (p[:, 2] >= b.bottom - 2.5) & (p[:, 2] <= b.top + 2.4)
                p = p[~fit]
            residual.append(p)
        # Ignore isolated depth outliers. A tilted surface yields a coherent
        # patch, including when the horizontal-top detector cannot fit it.
        from scipy.spatial import cKDTree

        P = np.vstack(residual)
        if len(P):
            count = cKDTree(P).query_ball_point(P, 6.0, return_length=True)
            P = P[count >= 5]
        self.points = P
        grid = np.full((161, 161), -100.0)
        ix = np.rint((P[:, :2] - self.base) * 0.5).astype(int)
        np.maximum.at(grid, (ix[:, 0], ix[:, 1]), P[:, 2])
        self.map = maximum_filter(grid, size=5)

        self.all = np.vstack(allpts)
        # A single edge depth must not veto an otherwise clear push.
        observed = self.all
        if len(observed):
            count = cKDTree(observed).query_ball_point(
                observed, 5.0, return_length=True
            )
            observed = observed[count >= 4]
        ix = np.rint((observed[:, :2] - self.base) * 0.5).astype(int)
        np.maximum.at(grid, (ix[:, 0], ix[:, 1]), observed[:, 2])
        self.full_map = maximum_filter(grid, size=13)

    def heights(self, xy):
        ij = np.rint((xy - self.base) * 0.5).astype(int).clip(0, 160)
        return self.full_map[ij[:, 0], ij[:, 1]]

    def vacant(self, binval):
        from scipy.spatial import cKDTree

        grid = (
            binval[:2]
            + np.array(np.meshgrid(np.arange(-84, 85, 7), np.arange(-60, 61, 6)))
            .reshape(2, -1)
            .T
        )
        margin = (binval[2:4] / 2 - abs(grid - binval[:2])).min(1)
        free = cKDTree(self.all[:, :2]).query(grid)[0]
        value = np.minimum(free, margin)
        if value.max() > 34:
            return grid[value.argmax()]

    def clearance(self, P):
        ij = np.rint((P[:, :2] - self.base) * 0.5).astype(int).clip(0, 160)
        return np.min(P[:, 2] - self.map[ij[:, 0], ij[:, 1]])

    def tilt(self, B, binval, attempt):
        # Work near a high ridge, displacing it away from walls and neighbours.
        p = self.points
        if len(p) < 35:
            return
        peak = p[p[:, 2].argmax()]
        local = p[np.linalg.norm(p[:, :2] - peak[:2], axis=1) < 31]
        if len(local) < 25:
            return
        z = np.percentile(local[:, 2], 99.3)
        if z < 29:
            return
        ridge = local[local[:, 2] > z - 4, :2].mean(0)
        xy = ridge - binval[:2]
        ridge = binval[:2] + np.clip(xy, 14 - binval[2:4] / 2, binval[2:4] / 2 - 14)
        A = np.arange(16) * np.pi / 8
        dirs = np.c_[np.cos(A), np.sin(A)]
        dest = ridge + dirs * 36
        S = np.minimum(56.0, (binval[2:4] / 2 - abs(dest - binval[:2])).min(axis=1))
        for b in B:
            if b.quality < 0.67:
                continue
            S -= np.maximum(0.0, 58 - np.linalg.norm(dest - b.xy, axis=1))
        S += 8 * np.cos(A - 2.3 * attempt)
        v = dirs[S.argmax()]
        start = binval[:2] + np.clip(
            ridge - 6 * v - binval[:2], 14 - binval[2:4] / 2, binval[2:4] / 2 - 14
        )
        high = self.heights(start + np.arange(0, 33, 6)[:, None] * v).max()
        if high > z + 4:
            return
        return start, z, v


def corner_stroke(boxes, binval, needed, history, obstacles):
    """Last resort for a block so close to the corner that the usual lead-in won't fit.

    Align the narrow side of the middle finger with the nearest wall normal.
    At the lip elevation, the tip extends 8.4 by 10.3 mm on each side.
    """
    center = binval[:2]
    limit = binval[2:4] / 2
    best = None
    value = -np.inf
    for b in boxes:
        if b.quality < 0.70 or b.bottom > 10:
            continue
        local = b.xy - center
        wall = limit - abs(local)
        if min(wall) > 30:
            continue
        yaw = 0.0 if wall.argmin() == 0 else -np.pi / 2
        margin = np.array([10.7, 12.7]) if yaw == 0 else np.array([12.7, 10.7])
        for angle in np.arange(24) * np.pi / 12:
            v = np.array([np.cos(angle), np.sin(angle)])
            start = center + np.clip(local - 6.5 * v, margin - limit, limit - margin)
            path = start + np.arange(0, 41, 5)[:, None] * v
            if (
                np.any(abs(path - center) > limit - margin)
                or obstacles.heights(path).max() > b.top + 2
            ):
                continue
            end = local + v * 28
            score = np.minimum(55, limit - abs(end)).sum() + 12 * (b.color in needed)
            for p, direction in history[-4:]:
                if np.linalg.norm(p - b.xy) < 12:
                    score -= 25 * (v @ direction)
            if score > value:
                value = score
                best = b, v, start, yaw
    return best
