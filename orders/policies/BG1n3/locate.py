"""Fit a horizontal scoop to the labelled cloud. Public inputs/outputs in metres."""
import numpy as np


def frame(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def locate(points, drawing, source, rotated=False):
    # Fit in mm. Use the printed dimensions and snap the top surface to
    # a layer to avoid vertical errors due to partial occlusion.
    p = np.asarray(points, dtype=float)*1000
    if len(p) < 100:
        return None
    boxes = np.array(drawing)*1000
    head, width, _ = boxes[0, 1]
    handle, stick, thick = boxes[-1, 1]
    half_length = (head+handle)*.5
    neck = (head-handle)*.5
    top = np.percentile(p[:, 2], 90)
    layer = round((top-source[4]*1000)/thick)
    if not 1 <= layer <= 3:
        return None
    z = source[4]*1000 + (layer-.5)*thick

    # Initial stock is nearly axis aligned. Use trimmed extents, since
    # a single misregistered boundary pixel can lie far from the tool.
    # Only the tool we pushed needs a free orientation search.
    p = p[abs(p[:, 2]-z) < thick*.5+2.]
    if len(p) < 100:
        return None
    if rotated:
        angles = np.deg2rad(np.arange(0, 180, 2.))
        projections = p[::2, :2] @ np.vstack((-np.sin(angles), np.cos(angles)))
        lo, hi = np.percentile(projections, [1, 99], axis=0)
        yaw = angles[(hi-lo).argmin()]
    else:
        lo, hi = np.percentile(p[:, :2], [.5, 99.5], axis=0)
        yaw = np.argmax(hi-lo)*np.pi/2
    # Resolve the half-turn using the wider bowl.
    basis = frame(yaw)
    lo, hi = np.percentile(p[:, :2] @ basis, [.4, 99.6], axis=0)
    center = basis @ ((hi+lo)*.5)
    x, y = ((p[:, :2]-center) @ basis).T
    if min(np.sum(x > 12), np.sum(x < -12)) < 12:
        return None
    if np.percentile(abs(y[x > 12]), 90) > np.percentile(abs(y[x < -12]), 90):
        yaw += np.pi

    # Linearize side-plane residuals in lateral translation and yaw.
    # Discard horizontal faces and corners, then tighten the inlier band.
    xy = p[abs(p[:, 2]-z) < thick/2-2., :2]
    for cutoff in (4.8, 3.1, 2.1, 1.8, 1.7):
        rot = frame(yaw)
        x, y = ((xy-center) @ rot).T
        end = abs(x) > half_length-4.5
        back = (abs(x-neck) < 2.5) & (abs(y) > stick*.5+2) & (abs(y) < width*.5-2)
        side = (abs(x) < half_length-4) & ((x < neck-8) | (x > neck+4))
        half_width = np.where(x > neck, stick*.5, width*.5)
        side &= abs(abs(y)-half_width) < cutoff
        if side.sum() < 25:
            return None
        xs = x[side]
        dy = y[side] - np.copysign(half_width[side], y[side])
        weights = 1/(1+(dy/(cutoff*.7))**2)
        design = np.column_stack((np.ones(len(xs)), xs))
        normal = (design.T*weights) @ design + np.diag([1., 200.])
        ty, da = np.linalg.solve(normal, design.T @ (dy*weights))
        # The end faces and the back of the bowl constrain translation
        # along the shaft. Use a median to reduce the influence of edges.
        err = np.r_[x[end]-np.copysign(half_length, x[end])+y[end]*da,
                    x[back]-neck+y[back]*da]
        tx = np.median(err) if len(err) > 15 else 0.
        center += rot @ [tx, ty]
        yaw += da
    # Independent consistency check using all five rectangular solids.
    # Most samples should fall near an actual face, including the end walls.
    local = np.column_stack(((p[:, :2]-center) @ frame(yaw), p[:, 2]-z))
    distance = np.full(len(local), np.inf)
    for origin, size in boxes:
        delta = np.abs(local-origin) - size*.5
        distance = np.minimum(distance, np.abs(delta.max(axis=1)))
    if np.mean(distance < 2.) < .82:
        return None
    return np.r_[center, z]*.001, yaw
