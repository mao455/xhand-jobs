"""Metric registration of an upright scoop from its two coloured depth views."""
import numpy as np


def rz(angle):
    s, c = np.sin(angle), np.cos(angle)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def locate(cloud, drawing, tray):
    """Fit two sides of the handle and the ends. Return (centre, yaw) in SI."""
    p = np.asarray(cloud, dtype=float)
    p = p[(np.abs(p[:,:2]-tray[:2]) < np.asarray(tray[2:4])*.5+.003).all(1)]
    if len(p) < 250:
        return None
    # Work in mm while fitting. Use quantiles to avoid depth outliers.
    p = 1000*p
    lo, hi = np.percentile(p, [.35,99.65], axis=0)
    axis = int(np.argmax(hi[:2]-lo[:2]))
    if hi[axis]-lo[axis] < 105 or hi[2]-lo[2] > 29:
        return None
    center = (lo+hi)*.5
    pos, length = 1000*np.array(drawing[-1])
    end = pos[0] + length[0]/2
    half = length[1]/2
    # The wider end is the blade. Infer the axial sign using both halves.
    x = p[:,axis]-center[axis]
    y = abs(p[:,1-axis]-center[1-axis])
    if min((x>15).sum(),(x<-15).sum()) < 60:
        return None
    theta = axis*np.pi/2
    if np.percentile(y[x>15],90) > np.percentile(y[x<-15],90):
        theta += np.pi
    floor = 1000*tray[4]
    z_ground = floor + length[2]/2
    center[2] = z_ground + length[2]*np.rint((center[2]-z_ground)/length[2])
    for tol in (6.,3.,2.,1.8):
        A = rz(theta)
        x,y,z = ((p-center)@A).T
        # Restrict registration to vertical side patches, excluding end caps
        # and the top surface, so that occlusion cannot skew the width.
        side = ((x > end-length[0]+4) & (x < end-4) &
                (abs(z) < length[2]/2-2) & (abs(abs(y)-half)<tol))
        if side.sum() < 55:
            return None
        xs = x[side]
        if xs.std() < 9:
            return None
        err = y[side] - half*np.sign(y[side])
        slope = ((xs-xs.mean())@err)/(len(xs)*xs.var())
        dy = err.mean() - slope*xs.mean()
        # Along the handle there is ample tolerance. Use the end faces.
        dx = np.mean(np.percentile(x,[.35,99.65]))
        center += A @ [dx,dy,0.]
        theta += np.arctan(slope)
    if np.median(abs(err))>.95 or abs(dy)>.6 or abs(slope)>.02:
        return None
    return center*.001, theta
