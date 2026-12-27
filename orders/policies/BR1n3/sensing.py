"""Fit the two vertical handle faces of an upright scoop to registered colour points."""
import numpy as np


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def locate(points, drawing, tray):
    """Return centre and yaw or reject a cloud that does not constrain a pinch."""
    p = np.asarray(points, dtype=float)
    if len(p) < 120:
        return None
    xy = p[:, :2]
    keep = (np.abs(xy-tray[:2]) < np.array(tray[2:4])/2+.003).all(axis=1)
    p = p[keep & (p[:, 2] > tray[4]-.004) & (p[:, 2] < tray[4]+.054)]
    if len(p) < 120:
        return None
    handle, dims = drawing[-1]
    half = dims[1]/2
    length = handle[0] + dims[0]/2
    height = dims[2]
    ztop = np.quantile(p[:,2], .85)
    levels = tray[4] + height*np.arange(1,3)
    top = levels[np.argmin(abs(levels-ztop))]
    if abs(ztop-top) > .004:
        return None
    xy = p[:, :2]
    # Use the longer axis and the asymmetry in width to find the handle end.
    axis = np.linalg.eigh(np.cov(xy.T))[1][:,1]
    yaw = np.arctan2(axis[1],axis[0])
    x, y = (xy @ axes(yaw)).T
    lo,hi = np.quantile(x, [.005,.995])
    if hi-lo < 1.6*length:
        return None
    if y[x>hi-.048].std() > y[x<lo+.048].std():
        yaw += np.pi
    # Fit both side planes jointly, excluding horizontal and end faces.
    mid = (p[:,2] < top-.002) & (p[:,2] > top-height+.002)
    for it in range(4):
        x, y = (xy @ axes(yaw)).T
        cx = np.mean(np.quantile(x, [.002,.998]))
        x -= cx
        select = mid & (x > handle[0]-dims[0]/2+.006) & (x < length-.005)
        X, Y = x[select], y[select]
        if len(X) < 40:
            return None
        side = y[(x > .002) & (x < length-.003)]
        if len(side) < 40:
            return None
        cy = np.mean(np.quantile(side, [.01,.99]))
        width = np.where(Y > cy, half, -half)
        good = abs(Y-cy-width) < (.010, .004, .002, .0016)[it]
        if good.sum() < 35 or np.ptp(X[good])<.028:
            return None
        slope, intercept = np.linalg.lstsq(
            np.stack((X[good], np.ones(good.sum())),axis=1),
            (Y-width)[good],rcond=None)[0]
        center = axes(yaw) @ [cx,intercept]
        yaw += np.arctan(slope)
    yaw = (yaw+.5*np.pi)%(2*np.pi)-.5*np.pi
    return np.r_[center,top-height/2],yaw
