"""Vertical approach clearance from swept fingertip samples and the current order."""

import numpy as np
from pathlib import Path
from robot import rz
from grip import Grip
from dataclasses import dataclass


@dataclass
class Pick:
    part: object
    pos: np.ndarray
    grip: Grip
    angle: float
    clearance: float
    score: float
    shift: float


class Planner:
    def __init__(self):
        with np.load(Path(__file__).with_name("bundle") / "tips.npz") as f:
            self.samples = {int(k): f[k] for k in f}

    def options(self, source, parts, penalties):
        center = np.array(source[:2])
        half = np.array(source[2:4]) * 0.5
        wall = source[4] + source[5]
        nearby = [(b, rz(b.yaw)[:2, :2]) for b in parts]
        out = []
        for item, _ in nearby:
            h = item.size[2]
            xyz = item.p.copy()
            xyz[2] += max(0.0025, 0.0158 - h / 2)
            others = [
                (b, U)
                for b, U in nearby
                if b is not item and np.linalg.norm(item.p[:2] - b.p[:2]) < 0.167
            ]
            for j in range(4):
                a = (item.yaw + j * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
                width = item.size[1 - j % 2]
                g = Grip(width, a)
                points = self.samples[
                    min(self.samples, key=lambda w: abs(w - width * 1000))
                ]
                xy = points[:, :2] @ g.S[:2, :2].T + xyz[:2]
                z = points[:, 2] + xyz[2]
                edge = xy[: np.searchsorted(z, wall + 0.005)] - center
                obstacles = []
                for b, U in others:
                    k = np.searchsorted(z, b.top + 0.005)
                    if not k:
                        continue
                    obstacles.append(
                        (
                            (xy[:k] - b.p[:2]) @ U,
                            b.size[:2] * 0.5,
                            z[:k] - b.top,
                            g.S[:2, 0] @ U,
                        )
                    )
                for shift in [0.0, -0.0055, 0.0055]:
                    axis = shift * g.S[:2, 0]
                    delta = half - abs(edge + axis)
                    gap = np.min(
                        np.maximum(delta.min(1), z[: len(edge)] - wall), initial=0.010
                    )
                    for xy0, r, dz, unit in obstacles:
                        sep = abs(xy0 + shift * unit) - r
                        gap = min(
                            gap, np.maximum(np.maximum(sep[:, 0], sep[:, 1]), dz).min()
                        )
                    pos = xyz + g.S[:, 0] * shift
                    score = (
                        1000 * min(gap, 0.006)
                        + 350 * (item.p[2] - 0.020)
                        - 1.0 * abs(a)
                        - abs(shift) * 480
                        + 4 * item.quality
                    )
                    score -= penalties.get(item.key, 0) * 15
                    score -= max(0, width - 0.034) * 360
                    out.append(Pick(item, pos, g, a, gap, score, shift))
                    if gap > 0.004 and not shift:
                        break
        return sorted(out, key=lambda x: -x.score)


def covered(item, parts):
    return any(
        b.top > item.top + 0.012 and np.linalg.norm(item.p[:2] - b.p[:2]) < 0.037
        for b in parts
        if b is not item
    )


def slide_vector(item, source, parts, attempt):
    # Prefer translation into an open region. Keep the path as well as
    # the endpoint clear. The block typically follows 75-90% of the stroke.
    angles = np.arange(24) * (np.pi / 12) + 0.077 * attempt
    vec = np.array([np.cos(angles), np.sin(angles)]).T
    xy = item.p[:2]
    others = np.array([b.p[:2] for b in parts if b is not item])
    scores = []
    for distance in [0.043, 0.030, 0.020]:
        end = xy + distance * 0.84 * vec
        wall = (np.array(source[2:4]) / 2 - abs(end - source[:2])).min(1)
        score = np.minimum(wall, 0.069) - np.maximum(0, 0.028 - wall) * 3
        if len(others):
            dist = np.linalg.norm(end[:, None] - others, axis=2).min(1)
            mid = np.linalg.norm((xy + end[:, None]) / 2 - others, axis=2).min(1)
            score += (
                np.minimum(dist, 0.092)
                - 4 * np.maximum(0.045 - dist, 0)
                - 3 * np.maximum(0.038 - mid, 0)
            )
        score += distance * 0.19
        k = int(np.argmax(score))
        scores.append((score[k], distance * vec[k]))
    return max(scores, key=lambda x: x[0])[1]


def vacant(source, parts, item):
    """Temporary placement in the source to uncover the first order."""
    pts = (
        np.array(
            [
                (x, y)
                for x in np.linspace(-0.084, 0.084, 11)
                for y in np.linspace(-0.063, 0.063, 9)
            ]
        )
        + source[:2]
    )
    dist = [
        np.linalg.norm(pts - p.p[:2], axis=1) - max(0, p.top - 0.041)
        for p in parts
        if p is not item
    ]
    margin = (np.array(source[2:4]) / 2 - abs(pts - source[:2])).min(1)
    score = (
        np.minimum(np.min(dist, axis=0), 0.103) + np.minimum(margin, 0.060) * 0.5
        if dist
        else margin
    )
    return np.r_[pts[score.argmax()], 0.071]
