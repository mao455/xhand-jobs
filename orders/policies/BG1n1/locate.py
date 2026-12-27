"""Estimate the centre and handle direction of a settled, horizontal scoop."""
import numpy as np

from robot import rz


def locate(points, drawing, tray):
    """Return (world xyz, yaw), or None while waiting for a usable exposure."""
    p = np.asarray(points, dtype=float)
    if len(p) < 120:
        return None
    p = p[(np.abs(p[:, 0] - tray[0]) < tray[2] / 2 + .01)
          & (np.abs(p[:, 1] - tray[1]) < tray[3] / 2 + .01)
          & (p[:, 2] > tray[4] - .005) & (p[:, 2] < tray[4] + .056)]
    if len(p) < 120:
        return None

    # Rounded axis from the outline. The handle is the narrower of the two ends.
    lo, hi = np.quantile(p, [.003, .997], axis=0)
    center = (lo + hi) / 2
    yaw = np.pi / 2 if hi[1] - lo[1] > hi[0] - lo[0] else 0.
    x, y, _ = ((p - center) @ rz(yaw)).T
    left, right = y[x < -.025], y[x > .025]
    if min(len(left), len(right)) < 25:
        return None
    if np.std(right) > np.std(left):
        yaw -= np.pi
        x, y = -x, -y

    # The long narrow solid in the drawing is the square handle.
    pos, size = max(drawing, key=lambda box: box[1][0])
    end = pos[0] + size[0] / 2
    half_width = size[1] / 2
    height = size[2]
    stacked = hi[2] - tray[4] > 1.5 * height
    center[2] = tray[4] + height * (1.5 if stacked else .5)

    # Side faces share a slope. Remove the signed projected half width, fit a
    # common centre line, then shrink the inlier band. Ignore top and end faces.
    side = (x > .001) & (x < end - .009) & (abs(p[:, 2] - center[2]) < height * .38)
    u, v = x[side], y[side]
    slope = shift = 0.
    for radius in (.009, .003, .0018):
        mid = v - np.sign(v) * half_width * np.sqrt(1 + slope * slope)
        keep = np.abs(mid - shift - slope * u) < radius
        if keep.sum() < 35 or np.ptp(u[keep]) < .022:
            return None
        design = np.column_stack([u[keep], np.ones(keep.sum())])
        slope, shift = np.linalg.lstsq(design, mid[keep], rcond=None)[0]

    center += rz(yaw)[:, 1] * shift
    yaw += np.arctan(slope)
    # The end cap constrains the remaining translation along the handle.
    x, y, z = ((p - center) @ rz(yaw)).T
    cap = (abs(y) < half_width - .002) & (abs(z) < .009) & (x > end - .004)
    if cap.sum() > 15:
        center += rz(yaw)[:, 0] * (np.median(x[cap]) - end)
    return center, yaw
