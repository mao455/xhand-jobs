"""Rank two-sided grasps by visible clearance and by clearance to the bin lip."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from perception import rot, source_points
from scipy.spatial import cKDTree

with np.load(Path(__file__).parent / "bundle/pads.npz") as f:
    PADS = {k: f[k].astype(float) for k in f.files}


@dataclass
class Pick:
    color: str
    xy: np.ndarray
    z: float
    yaw: float
    w: float
    score: float
    lip: float
    free: float
    b: object
    shift: float


def candidates(boxes, points, order, history):
    src = np.array(order["bins"]["source"]) * 1000
    for b in boxes:
        if b.noise > 1.35:
            continue
        z = b.top - min(22.5, b.height - 4.5)
        # Reject buried parts and remove the current box from the obstacle cloud.
        nearby = points[
            (np.abs(points[:, :2] - b.xy).max(1) < 85) & (points[:, 2] > z - 1)
        ]
        relative = nearby[:, :2] - b.xy
        L = relative @ rot(b.a)
        inside = (abs(L) < [b.length * 0.5 + 2, b.width * 0.5 + 2]).all(1)
        if (inside & (nearby[:, 2] > b.top + 3)).sum() > 12:
            continue
        others = ~inside
        h = nearby[others, 2] - z
        for k in range(4):
            a = (b.a + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            w = b.width if k % 2 == 0 else b.length
            length = b.length if k % 2 == 0 else b.width
            U = rot(a)
            x, y = (relative[others] @ U).T
            t = y < 0
            # Approximate swept side and back contours, in the horizontal plane.
            clearance = np.maximum(
                np.abs(y)
                - w / 2
                - np.where(
                    t, np.minimum(48, 18 + 0.8 * h), np.minimum(33, 19 + 0.39 * h)
                ),
                w / 2 - abs(y) - 0.5,
            )
            left = np.where(t, np.minimum(28, 10 + 0.5 * h), 18.5)
            right = np.where(t, 15, 18.5)
            pts = np.vstack([PADS[f"{int(w)}_{j}"] for j in range(2)])
            low = pts[pts[:, 2] < src[4] + src[5] - z + 1, :2] @ U.T
            lo = low.min(0) if len(low) else np.zeros(2)
            hi = low.max(0) if len(low) else np.zeros(2)
            for shift in (0.0, 2.8, -2.8, 4.8, -4.8):
                xy = b.xy + U[:, 0] * shift
                off = xy - src[:2]
                lip = min(
                    (src[2:4] / 2 - hi - off).min(), (src[2:4] / 2 + lo + off).min()
                )
                distances = np.maximum(
                    clearance, np.maximum(shift - left - x, x - shift - right)
                )
                free = distances.min(initial=15)
                # Limit the effect of the last few noisy edge samples to 3 mm.
                if len(distances) >= 4 and free < 8:
                    free = min(free + 3, np.partition(distances, 3)[3])
                penalty = sum(
                    20 if np.cos(a - ang) > 0.94 else 3
                    for old, ang in history
                    if np.linalg.norm(old - xy) < 13
                )
                penalty += (
                    abs(shift) * 0.55 + max(0, abs(shift) + 11 - length / 2) * 1.6
                )
                score = (
                    min(lip, 5) * 0.65
                    + min(free, 8) * 0.65
                    + max(b.top - 46, 0) * 0.35
                    - max(0, 1 - lip) * 8
                    - max(0, 1 - free) * 3
                    - abs(a) * 0.62
                    - b.noise * 4
                    - penalty
                    + (length - w) * 0.055
                )
                yield Pick(b.color, xy, z, a, w, score, lip, free, b, shift)


def restage(options, points, order, wanted):
    """Move a covering block within source if its colour is already fulfilled."""
    if len(wanted) != 1:
        return None
    src = np.array(order["bins"]["source"]) * 1000
    pick = max(
        (
            p
            for p in options
            if p.color not in wanted
            and p.b.top - p.b.height > src[4] + 16
            and p.b.noise < 0.8
            and p.score > -3
        ),
        key=lambda p: p.score,
        default=None,
    )
    if pick is None:
        return None
    # Leave a full horizontal diagonal between centres. The hand opens above the lip.
    grid = np.mgrid[-90:91:6, -66:67:6].reshape(2, -1).T + src[:2]
    wall = (src[2:4] / 2 - abs(grid - src[:2])).min(1)
    free = cKDTree(points[:, :2]).query(grid)[0]
    i = np.argmax(np.minimum(wall, 46) + np.minimum(free, 65) * 1.35)
    if free[i] > 37:
        return pick, grid[i]


def peak_stroke(points, src, attempt):
    """Clear the high edge of a leaning block with no usable horizontal face."""
    if not len(points):
        return None
    z = np.percentile(points[:, 2], 99.25)
    peak = points[points[:, 2] > z - 2, :2]
    anchor = peak[np.argmax(peak[:, 0])]
    xy = np.mean(peak[np.linalg.norm(peak - anchor, axis=1) < 24], 0)
    v = src[:2] - xy
    a = np.arctan2(v[1], v[0]) + np.array([0, 0.87, -0.87, 1.9, -1.9, 3.1])[attempt % 6]
    v = np.array([np.cos(a), np.sin(a)])
    safe = src[2:4] / 2 - 15
    xy = src[:2] + np.clip(xy - src[:2], -safe, safe)
    end = src[:2] + np.clip(xy - src[:2] + v * 37, -safe, safe)
    if np.linalg.norm(end - xy) < 18:
        end = xy + 37 * (src[:2] - xy) / np.linalg.norm(src[:2] - xy)
    return xy, z - 3, end - xy


def separate(boxes, points, order, wanted, strokes, clouds):
    """Plan a short stroke across an exposed top toward available floor space."""
    src = np.array(order["bins"]["source"]) * 1000
    best = -1e9
    result = None
    attempt = len(strokes)
    target = source_points(clouds[wanted[0]], src) if len(wanted) == 1 else points
    # Prioritize unresolved peaks in the requested colours even if unrelated
    # floor blocks would be easier to move.
    known = np.zeros(len(target), bool)
    for b in boxes:
        if b.noise < 1.2 and b.color in wanted:
            known |= (
                abs((target[:, :2] - b.xy) @ rot(b.a))
                < np.array([b.length, b.width]) * 0.5 + 2
            ).all(1) & (target[:, 2] < b.top + 3)
    missed = target[~known]
    if len(missed) > 55 and (
        attempt % 3 != 2
        and np.percentile(missed[:, 2], 98) > src[4] + 42
        or attempt % 4 == 2
    ):
        return peak_stroke(missed, src, attempt)
    for b in boxes:
        if b.noise > 1.2:
            continue
        inside = (
            abs((points[:, :2] - b.xy) @ rot(b.a))
            < np.array([b.length, b.width]) * 0.5 + 2
        ).all(1)
        if (inside & (points[:, 2] > b.top + 3)).sum() > 10:
            continue
        # Try directions around the piece as well as the line back to the bin centre.
        other = points[~inside & (points[:, 2] > b.top - b.height + 3), :2][::4]
        a = np.arctan2(*(src[:2] - b.xy)[::-1]) + np.arange(20) * np.pi / 10
        vec = np.stack([np.cos(a), np.sin(a)], 1)
        endpoints = b.xy + vec * 31
        wall = (src[2:4] / 2 - abs(endpoints - src[:2])).min(1)
        free = np.full(len(a), 65.0)
        if len(other):
            free = np.linalg.norm(other[:, None, :] - endpoints, axis=2).min(0)
        weight = (
            np.minimum(55, wall)
            + np.minimum(free, 48) * 0.88
            + np.minimum(0, free - 20) * 3
            + np.minimum(0, wall - 30) * 5
            - b.noise * 10
            + (48 if b.color in wanted else 0)
            + max(0, b.top - 50)
        )
        for j, (from_xy, to_xy) in enumerate(reversed(strokes[-5:])):
            weight -= (
                np.maximum(0, 36 - np.linalg.norm(endpoints - from_xy, axis=1))
                * 1.4
                / (j + 1)
            )
            if np.linalg.norm(to_xy - b.xy) < 17:
                weight -= 22 / (j + 1)
        for j in np.argsort(-weight)[:3]:
            v = vec[j]
            shift = min(10.0, 6.5 + 0.4 * max(b.height - 30, 0))
            while (
                shift > 0
                and (abs(b.xy - v * shift - src[:2]) > src[2:4] / 2 - 11).any()
            ):
                shift -= 1
            val = weight[j] + (2 if v[0] < 0.1 else 0)
            if val > best:
                best = val
                result = b.xy - v * shift, b.top, v * 41
    if result is None or (
        len(missed) > 90
        and not any(b.color in wanted and b.noise < 1.2 for b in boxes)
        and attempt % 3 != 2
    ):
        return peak_stroke(target if len(target) > 40 else points, src, attempt)
    return result
