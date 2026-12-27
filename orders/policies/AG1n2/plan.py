"""Rank pick poses and, when access is blocked, short thumb drags.

Box coordinates and sampled hand vertices are in mm. Offsets used directly
with Robot.ik are in metres. Every pose is relative to the fitted rectangle.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from see import Part, rot


@dataclass
class Grip:
    w: int
    mode: int
    v: np.ndarray
    R: np.ndarray
    offset: np.ndarray
    opened: np.ndarray
    closed: np.ndarray


@dataclass
class Pick:
    p: Part
    yaw: float
    g: Grip
    z: float
    wall: float
    near: float
    merit: float


def load():
    out = {}
    with np.load(Path(__file__).parent / "bundle/grasp.npz") as data:
        for w in range(26, 41):
            out[w] = []
            for j in range(3):
                key = f"g{w}_{j}"
                a = data[key + "_param"]
                out[w].append(
                    Grip(
                        w, j, data[key], a[:9].reshape(3, 3), a[9:12], a[12:24], a[24:]
                    )
                )
    return out


def margin(xy, z, b):
    # Positive if each hand sample is inside the tray or above its rim.
    return np.maximum(
        np.maximum(abs(xy[:, 0] - b[0]) - b[2] / 2, abs(xy[:, 1] - b[1]) - b[3] / 2)
        * -1,
        z - (b[4] + b[5]),
    ).min()


def candidates(parts, tray, grips, need, recent=(), extra=False):
    # Four choices of opposed faces. The extra pass allows a shallow,
    # slightly oblique pinch at a small cost in contact quality.
    offers = []
    for p in parts:
        if need[p.col] <= 0:
            continue
        z = p.top - (7.5 if extra else 9)
        nearby = [
            b
            for b in parts
            if b is not p and b.top > z - 15 and np.linalg.norm(b.xy - p.xy) < 105
        ]
        if any(b.top > p.top + 12 and np.linalg.norm(b.xy - p.xy) < 30 for b in nearby):
            continue
        for n in range(4):
            nom = p.yaw + n * math.pi / 2
            for off in (-0.105, 0.105) if extra else (0.0,):
                a = (nom + off + math.pi) % (2 * math.pi) - math.pi
                for g in grips[int(p.size[1 - n % 2])]:
                    xy = g.v[:, :2] @ rot(a).T + p.xy
                    ht = g.v[:, 2] + z
                    wall = margin(xy, ht, tray)
                    if wall < 1.2:
                        continue
                    # Signed clearance to other fitted blocks in their local axes.
                    near = 50.0
                    for b in nearby:
                        uv = (xy - b.xy) @ rot(b.yaw)
                        sep = np.maximum(
                            abs(uv[:, 0]) - b.size[0] / 2, abs(uv[:, 1]) - b.size[1] / 2
                        )
                        near = min(near, np.maximum(sep, ht - b.top).min())
                    merit = (
                        1.8 * min(near, 7)
                        + 0.55 * min(wall, 7)
                        + 4 * min(near, 0)
                        + 0.10 * p.top
                        + 5 * p.score
                        - abs(a)
                        - g.mode * 0.4
                        - 3 * extra
                    )
                    for old in recent:
                        if np.linalg.norm(p.xy - old.p.xy) < 10:
                            merit -= 5 + 24 * (abs(math.sin(a - old.yaw)) < 0.3)
                    offers.append(Pick(p, a, g, z, wall, near, merit))
    return sorted(offers, key=lambda c: -c.merit)


def slides(parts, tray, need, recent):
    options = []
    for p in parts:
        if any(b.top > p.top + 12 and np.linalg.norm(b.xy - p.xy) < 34 for b in parts):
            continue
        local = p.xy - tray[:2]
        others = np.array([b.xy - p.xy for b in parts if b is not p]).reshape(-1, 2)
        for a in np.arange(-12, 12) * math.pi / 12:
            # Drag along the palm's -y axis. Start towards the trailing edge.
            direction = np.array([math.sin(a), -math.cos(a)])
            start = local - 9.5 * direction
            avail = tray[2:4] / 2
            if min(avail - abs(start)) < 8:
                continue
            for travel in (47, 32):
                off = direction * travel
                wall = min(avail - abs(local + off))
                if wall < 24:
                    continue
                dist = np.linalg.norm(others - off, axis=1).min(initial=100)
                mid = np.linalg.norm(others - 0.5 * off, axis=1).min(initial=100)
                if min(dist, mid) < 28:
                    continue
                score = (
                    3 * p.score
                    + 10 * (need[p.col] > 0)
                    + 0.20 * min(wall, 65)
                    + 0.3 * min(65, dist)
                    + 0.2 * min(50, mid)
                )
                score += (
                    0.12 * travel - 0.075 * np.linalg.norm(local + off) - 0.3 * abs(a)
                )
                score -= sum(
                    18
                    for xy, angle in recent
                    if np.linalg.norm(p.xy - xy) < 20 and math.cos(angle - a) > 0.5
                )
                options.append((score, p, a, direction, travel))
    return sorted(options, key=lambda x: -x[0])
