"""Planar registration of a scoop against its drawing, in metres."""
import numpy as np

from robot import rz


def locate(cloud, drawing, floor):
    if len(cloud) < 150:
        return None
    points = np.asarray(cloud, dtype=float)
    bottom, _, _, back, handle = drawing
    length = handle[0][0] + handle[1][0]/2  # origin to either end
    width = bottom[1][1]/2
    wall = back[1][0]
    neck = handle[0][0] - handle[1][0]/2
    half = handle[1][1]/2
    thick = handle[1][2]

    # In the settled tray the tool rests on the floor or on another tool.
    top = np.quantile(points[:, 2], .94)
    z = floor + thick * (1.5 if top > floor + 1.5*thick else .5)
    # Select vertical faces away from the lip, internal floor and top.
    xy = points[(points[:, 2] > z-.004) & (points[:, 2] < z+.010), :2]
    if len(xy) < 100:
        return None

    lo, hi = np.quantile(points[:, :2], [.004, .996], axis=0)
    origin = (lo + hi)/2
    long = np.argmax(hi - lo)
    if hi[long] - lo[long] < 1.6*length:
        return None
    # Initialize to the closest tray axis. The wide part is at negative x.
    v = xy - origin
    wide = v[np.abs(v[:, 1-long]) > half + .007]
    if len(wide) < 15:
        return None
    theta = long*np.pi/2 + (np.pi if np.median(wide[:, long]) > 0 else 0)

    # Assign points to visible faces and solve for translation and yaw.
    # Tighten the robust weights as the axis estimate converges.
    for iteration in range(7):
        basis = rz(theta)[:2, :2]
        x, y = ((xy - origin) @ basis).T
        side = np.where(abs(y) > width - wall/2, width, width - wall)
        edge = np.where(x > neck, half, side)
        dy = y - np.copysign(edge, y)
        shoulder = (abs(y) > half) & (x > neck - wall/2)
        plate = np.where(shoulder, neck, neck - wall)
        end = np.where(x < -.04, -length, np.where(x > .03, length, plate))
        dx = x - end
        along = (abs(dx) < abs(dy)) & ((end != -length) | (abs(y) > width - wall - .001))
        residual = np.where(along, dx, dy)
        J = np.column_stack((along, ~along, np.where(along, -y, x)))
        scale = max(.0013, .004 * .68**iteration)
        weight = 1. / (1. + (residual / scale)**2)
        normal = J.T @ (weight[:, None] * J)
        delta = np.linalg.solve(normal + 1e-9*np.eye(3), J.T @ (weight * residual))
        origin += basis @ delta[:2]
        theta += delta[2]

    if np.median(abs(residual)) > .0015 or not np.isfinite(theta):
        return None
    # Keep the same wrist branch on either side of the pi discontinuity.
    theta = (theta + np.pi/2) % (2*np.pi) - np.pi/2
    return np.r_[origin, z], theta


def visible_in(cloud, tray, stacked=False):
    """Check the location of the visible samples after the hand has cleared."""
    if len(cloud) < 60:
        return False
    p = np.asarray(cloud)
    inside = (np.abs(p[:, :2] - tray[:2]) < np.asarray(tray[2:4])/2 + .002).all(axis=1)
    height = .059 if stacked else .035
    return np.mean(inside) > .97 and np.quantile(p[:, 2], .90) < tray[4] + height
