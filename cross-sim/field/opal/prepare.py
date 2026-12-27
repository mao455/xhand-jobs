"""Rebuild the link-local geometry archive from the supplied URDF/STLs (offline)."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent
MOUNT = "xhand_xarm_90_degree_mount"


def mesh(path, link, role):
    node = link.find(role)
    spec = node.find('geometry/mesh')
    scale = np.fromstring(spec.get('scale', '1 1 1'), sep=' ')
    origin = np.fromstring(node.find('origin').get('xyz'), sep=' ')
    assert not np.any(np.fromstring(node.find('origin').get('rpy'), sep=' '))
    facets = np.fromfile(path.parent / spec.get('filename'), offset=84,
                         dtype='3f,(3,3)f,u2')['f1']
    return facets.astype(float) * (1000 * scale), origin * 1000


def extent(x):
    p = x.reshape(-1, 3)
    return np.array([p.min(0), p.max(0)])


def split(tri, axis, cuts):
    # A slab clips each triangle at its vertices and at linear edge crossings.
    a = tri.reshape(-1, 3)
    b = np.roll(tri, 1, 1).reshape(-1, 3)
    left = -np.inf
    rim = a[:0]
    for right in [*cuts, np.inf]:
        hit = (a[:, axis] < right) & (b[:, axis] > right)
        p, d = a[hit], b[hit] - a[hit]
        cross = p + d * ((right - p[:, axis]) / d[:, axis])[:, None]
        # Include both orientations, even for open CAD shells.
        hit = (a[:, axis] > right) & (b[:, axis] < right)
        p, d = a[hit], b[hit] - a[hit]
        cross = np.vstack([cross, p + d * ((right - p[:, axis]) / d[:, axis])[:, None]])
        yield np.vstack([rim, a[(left <= a[:, axis]) & (a[:, axis] <= right)], cross])
        left, rim = right, cross


def hull(points, tolerance):
    # Grow an inscribed polytope to a maximum outer plane residual in mm.
    p = np.unique(points.round(5), axis=0)
    p = p[ConvexHull(p).vertices]
    sel = np.unique(np.r_[p.argmin(0), p.argmax(0)])
    while True:
        planes = ConvexHull(p[sel]).equations
        dist = p @ planes[:, :3].T + planes[:, 3]
        err = dist.max()
        if err <= tolerance:
            return p[sel], err
        sel = np.union1d(sel, dist[:, dist.max(0) > tolerance].argmax(0))


def normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    return n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)


def decimate(tri, target):
    """Batched endpoint edge collapse with accumulated squared face distances."""
    p, ids = np.unique(tri.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    f = ids.reshape(-1, 3)
    n = normals(p, f)
    plane = np.column_stack([n, -(p[f[:, 0]] * n).sum(1)])
    quad = np.zeros((len(p), 4, 4))
    for col in f.T:
        np.add.at(quad, col, plane[:, :, None] * plane[:, None, :])
    for _ in range(100):
        if len(f) <= target:
            break
        # Choose disjoint edges that minimize cost locally at both ends.
        edge = np.stack([f, np.roll(f, 1, 1)], axis=-1).reshape(-1, 2)
        a, b = np.unique(np.sort(edge, axis=1), axis=0).T
        q = quad[a]+quad[b]
        pa, pb = p[a], p[b]
        trial = np.stack([pa, pb, (pa+pb)*.5], axis=1)
        x = np.concatenate([trial, np.ones((len(q), 3, 1))], axis=2)
        cost = np.einsum('eki,eij,ekj->ek', x, q, x)
        choice = cost.argmin(1)
        value = cost.min(1) + 2e-5 * ((pa-pb)**2).sum(1)
        rank = value.argsort().argsort()
        low = np.full(len(p), len(a))
        np.minimum.at(low, a, rank)
        np.minimum.at(low, b, rank)
        take = np.flatnonzero((rank == low[a]) & (rank == low[b]))
        take = take[value[take].argsort()[:max(1, (len(f)-target)//2)]]
        if len(take) == 0:
            break
        i, j = a[take], b[take]
        p[i] = trial[take, choice[take]]
        quad[i] += quad[j]
        ids = np.arange(len(p))
        ids[j] = i
        f = ids[f]
        f = f[(f != np.roll(f, 1, 1)).all(1)]
    keep, ids = np.unique(f, return_inverse=True)
    return p[keep], ids.reshape(-1, 3)


def sections(name):
    if name == "right_hand_link":
        return 2, [-102, -90, -56, -23]
    if name == 'right_hand_thumb_rota_link1':
        return 0, [4, 49]
    if name == 'right_hand_thumb_rota_link2':
        return 0, [14]
    if name.endswith('link1') and 'hand' in name:
        return 2, [-48, -9]
    if name.endswith('link2') and 'hand' in name:
        return 2, [-14]
    return 2, []


def main():
    result = {}
    for filename in ('original/xarm7_original_xhand.urdf', 'hand/xhand_right.urdf'):
        path = ROOT / 'assets' / filename
        for link in ET.parse(path).findall('link'):
            name = link.get('name')
            hand = name.startswith('right_hand_')
            if hand and 'original' in filename:
                continue
            raw, origin = mesh(path, link, 'collision')
            if name == MOUNT:
                # Detailed manufactured envelope instead of the three visual blocks.
                vis = raw
            else:
                vis, offset = mesh(path, link, 'visual')
                vis += offset
            if hand or name == MOUNT:
                raw += origin
            else:
                delta = extent(raw) - extent(vis)
                print(name, 'max AABB error mm, translated / link-local',
                      np.round([abs(delta + origin).max(), abs(delta).max()], 4))
                assert abs(delta).max() < 2
            sizes, errs = [], []
            for k, cloud in enumerate(split(raw, *sections(name))):
                v, err = hull(cloud, .032 if hand else .08)
                result[f'{name}_c{k}'] = (v * .001).astype('<f4')
                sizes.append(len(v))
                errs.append(err)
            target = (2500 if name == 'right_hand_link' else 1250) if hand else 1800
            v, f = decimate(vis, target)
            result[name+'_v'] = (v * .001).astype('<f4')
            result[name+'_f'] = f.astype('<i4')
            print(name, 'hulls', sizes, 'plane_mm', round(max(errs), 4), 'faces', len(f),
                  'visual_AABB_mm', round(abs(extent(v)-extent(vis)).max(), 4), flush=True)
    np.savez_compressed(ROOT / 'geometry.npz', **result)


if __name__ == '__main__':
    main()
