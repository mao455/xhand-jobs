"""Clearance for top-down motion against the tray and visible stock, in mm."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from grasp import ref, grip, TOOL, arm
from vision import axes, detect, Box

LINKS = ('thumb_rota_link2', 'mid_link2', 'ring_link2', 'thumb_rota_link1',
         'mid_link1', 'ring_link1', 'index_rota_link2', 'pinky_link2')


def vertices(q):
    # Copy all links before changing the shared scratch configuration.
    r = ref()
    m, d = r.m, r.d
    r.check(np.r_[arm(.44, -.11, .13, 0), q])
    origin = d.xpos[r.idx] + TOOL
    parts = []
    for name in LINKS:
        g = m.geom('right_hand_' + name).id
        i = m.geom_dataid[g]
        start = m.mesh_vertadr[i]
        v = m.mesh_vert[start:start + m.mesh_vertnum[i]]
        world = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        parts.append((world-origin)*1000)
    return parts


@lru_cache(None)
def hulls(width):
    _, pre, contact, _, _ = grip(width/1000)
    return [np.vstack((a, b)) for a, b in zip(vertices(pre), vertices(contact))]


@lru_cache(None)
def sweep(width, height):
    """Approximate projections of the finger parts extending below height."""
    sections = []
    for v in hulls(width):
        u = v[v[:, 2] < height+1.5]
        if len(u) < 3:
            continue
        hull = ConvexHull(u[:, :2])
        sections.append((u[hull.vertices, :2], hull.equations))
    return sections


def clearance(xy, a, w, z, bins, near):
    R = axes(a)
    center = np.array(bins[:2])*1000
    limits = np.array(bins[2:4])*500
    wallz = round(sum(bins[4:6])*1000 - z)
    wall = 100
    for v, _ in sweep(w, wallz):
        wall = min(wall, np.min(limits - abs(v @ R.T + xy - center)))
    matter = 50
    pts = (near[:, :2]-xy) @ R
    # Round heights up so a single hull can cover a 6 mm slice.
    heights = np.ceil((near[:, 2]-z)/6).astype(int)*6
    for height in np.unique(heights):
        if height < 1:
            continue
        uv = pts[heights == height]
        for v, e in sweep(w, height):
            p = uv[(uv[:, 0] > v[:, 0].min()-9) & (uv[:, 0] < v[:, 0].max()+9)
                   & (uv[:, 1] > v[:, 1].min()-9) & (uv[:, 1] < v[:, 1].max()+9)]
            if len(p):
                # Positive outside the half-space intersection.
                matter = min(matter, (p @ e[:, :2].T + e[:, 2]).max(1).min())
    return wall, matter


@dataclass
class Plan:
    b: Box
    yaw: float
    w: float
    z: float
    wall: float
    gap: float
    score: float


def evaluate(b, bins, points, boxes):
    z = b.base + np.clip(b.top-b.base-20, 5, 10)
    rel = (points[:, :2]-b.xy) @ axes(b.a)
    outside = (np.abs(rel) > np.array([b.L, b.W])/2+2.5).any(1) | (points[:, 2] > b.top+2.5)
    near = points[outside & (points[:, 2] > z-1)]
    # Fill in missing back edges on other high-confidence boxes.
    extra = []
    for c in boxes:
        if b is c or c.top <= z or c.qual < .96:
            continue
        u = np.linspace(-.5, .5, 12)
        v = np.full_like(u, .5)
        edge = np.c_[np.r_[u, u, v, -v], np.r_[v, -v, u, u]] * [c.L, c.W]
        extra.append(np.c_[edge @ axes(c.a).T + c.xy, np.full(48, c.top)])
    if extra:
        near = np.vstack([near]+extra)
    out = []
    for j in range(4):
        yaw = (b.a+j*np.pi/2+np.pi) % (2*np.pi) - np.pi
        w = b.W if j % 2 == 0 else b.L
        wall, gap = clearance(b.xy, yaw, w, z, bins, near)
        score = min(wall, 7)*.35 + min(0, wall-2)*3 + min(gap, 8)*.38 + min(0, gap-1)*1.5
        score += .12*b.base + 7*min(1.4, b.qual) - .7*abs(yaw) - .12*(w-min(b.L, b.W))
        out.append(Plan(b, yaw, w, z, wall, gap, score))
    return out


def scan(order, clouds):
    bins = order['bins']['source']
    dims = np.rint(np.array(order['drawings'][0][0][1])*1000)
    boxes = []
    points = []
    for col in ['red', 'blue']:
        p = clouds[col]*1000.
        p = p[(abs(p[:, :2]-np.array(bins[:2])*1000) < np.array(bins[2:4])*500+5).all(1)]
        points.append(p)
        boxes += detect(p, col, dims, base=round(1000*bins[4]))
    points = np.vstack(points)
    plans = []
    for b in boxes:
        if b.qual > .78:
            plans += evaluate(b, bins, points, boxes)
    return sorted(plans, key=lambda g: -g.score), points, boxes
