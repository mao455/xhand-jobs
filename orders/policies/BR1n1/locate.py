"""Planar model registration of a scoop on a horizontal support."""
import numpy as np
from robot import rz


def locate(points, drawing, source):
    p = np.asarray(points, dtype=float)
    base = source[4]
    p = p[(p[:, 2] > base-.004) & (p[:, 2] < base+.055)]
    if len(p) < 100:
        return None

    # A coarse, axis-aligned extent is enough to distinguish layouts. The
    # narrower end points along the drawing's positive local x axis.
    lo, hi = np.quantile(p[:, :2], [.006, .994], axis=0)
    axis = np.argmax(hi-lo)
    mid = (hi+lo)/2
    end = p[:, axis]-mid[axis]
    trans = p[:, 1-axis]
    if min(np.sum(end > .022), np.sum(end < -.022)) < 20:
        return None
    high = np.ptp(np.quantile(trans[end > .022], [.015, .985]))
    low = np.ptp(np.quantile(trans[end < -.022], [.015, .985]))
    angle = axis*np.pi/2 + (np.pi if high > low else 0)

    # The upper part of the measured height distribution distinguishes resting
    # on the floor from resting on another scoop. Discard horizontal faces.
    head, width, _ = drawing[0][1]
    length, shaft, height = drawing[-1][1]
    level = int(np.quantile(p[:, 2], .84) > base+1.5*height)
    z = base + (.5+level)*height
    p = p[abs(p[:, 2]-z) < height/2-.0025]
    if len(p) < 80:
        return None
    xend = (length+head)/2
    neck = xend-length
    wall = drawing[1][1][1]

    # Match the handle sides, outer and inner bowl sides and the end planes.
    # Downweight large residuals and exclude ambiguous points near corners.
    for band in (.006, .003, .002, .0016, .0016):
        U = rz(angle)[:2, :2]
        x, y = ((p[:, :2]-mid) @ U).T
        side = np.where(x > neck, shaft/2, width/2)
        inside = (x < neck-wall) & (p[:, 2] > z-.0045) & (abs(y) < (width-wall)/2)
        side = np.where(inside, side-wall, side)
        dy = y-np.copysign(side, y)
        dx = x-np.copysign(xend, x)
        use_y = (abs(dy) < band) & (abs(dx) > .004) & (abs(x-neck) > .009)
        use_x = (abs(dx) < band) & (abs(dy) > .003)
        ny, nx = use_y.sum(), use_x.sum()
        if min(nx, ny) < 10:
            return None
        # Jacobian of plane offsets wrt local translations and world yaw.
        J = np.empty((ny+nx, 3))
        J[:ny, :2] = [0, 1]
        J[:ny, 2] = x[use_y]
        J[ny:, :2] = [1, 0]
        J[ny:, 2] = -y[use_x]
        residual = np.concatenate([dy[use_y], dx[use_x]])
        w = 1/(1+(residual/(.6*band))**2)
        delta = np.linalg.lstsq(J*w[:, None], residual*w, rcond=None)[0]
        mid += U @ delta[:2]
        angle += delta[2]
    return np.r_[mid, z], angle
