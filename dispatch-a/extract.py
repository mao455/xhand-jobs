"""Summarize registered RGB-D point clouds from two fixed cameras."""

import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.spatial import cKDTree


def extract(o, clouds, z, q, cmd):
    """Use a color-to-world-XYZ map (m), optical depth (m), q and command (rad)."""
    x, y, w, d, b, _ = o["bins"]["source"]
    lim = np.array([w, d]) * 500
    parts = []
    for v in clouds.values():
        v = (v - [x, y, b]) * 1000
        v = v[(np.abs(v[:, :2]) < lim + 1).all(1) & (v[:, 2] > 3) & (v[:, 2] < 125)]
        if len(v) < 8:
            continue
        ij = ((v[:, :2] + lim + 4) // 3).astype(int).T
        mask = np.zeros((90, 75), bool)
        mask[tuple(ij)] = True
        labels, n = label(binary_dilation(mask), np.ones((3, 3)))
        ids = labels[tuple(ij)]
        for i in range(1, n + 1):
            pts = v[ids == i]
            if len(pts) >= 14 and np.linalg.norm(np.ptp(pts[:, :2], axis=0)) >= 10:
                parts.append(pts)

    def pct(a, p=10):
        return round(float(np.percentile(a, p)), 4) if len(a) else None

    walls = [
        max(0, float(np.min(lim - np.percentile(abs(v[:, :2]), 98, axis=0))))
        for v in parts
    ]
    trees = [cKDTree(v) for v in parts]
    gaps = (
        [
            min(float(t.query(v)[0].min()) for j, t in enumerate(trees) if i != j)
            for i, v in enumerate(parts)
        ]
        if len(parts) > 1
        else []
    )
    obs = dict(
        profile="xarm7_xhand_v1",
        age_ms=1000 * 4 / 60,
        visible_count_est=len(parts) or None,
        wall_gap_p10_mm=pct(walls),
        neighbor_gap_p10_mm=pct(gaps),
        pile_height_p90_mm=pct(np.vstack(parts)[:, 2], 90) if parts else None,
        valid_depth_fraction=float(((z > 0.105) & (z < 1.6)).mean()),
        q_rad=q.tolist(),
        cmd_rad=cmd.tolist(),
    )
    return dict(
        order=dict(
            goal="sort_then_clear",
            requested_counts=o["first"],
            total_count_if_public=8,
            remaining_s=180 - 4 / 60,
        ),
        observation=obs,
    )
