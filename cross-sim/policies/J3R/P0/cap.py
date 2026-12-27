"""Estimate the horizontal pose of an upright marked rectangular cap."""
import numpy as np
from robot import rz


def fit_cap(cloud, size, center, nominal_yaw=0., yaw_range=.47):
    """Return x,y,yaw and RMS lateral residual. center is the cap, not the foot."""
    xyz = np.asarray(cloud, dtype=float)
    if len(xyz) < 70:
        return None
    center = np.asarray(center)
    d = xyz-center
    # Keep the four side faces. Ignore points near top/bottom and far outliers.
    keep = (np.abs(d[:,2]) < size[2]/2-.004) & (np.sum(d[:,:2]**2,axis=1)<.063**2)
    xy = d[keep,:2]
    if len(xy) < 60:
        return None
    half = .5*np.asarray(size[:2])
    # Initialize with calipers, then align each observed side to its known plane.
    a = np.linspace(nominal_yaw-yaw_range, nominal_yaw+yaw_range, 61)
    vec = np.array([np.cos(a),np.sin(a)])
    sample = xy[::max(1,len(xy)//500)]
    x = sample @ vec
    y = sample @ np.stack((-vec[1],vec[0]))
    w = x.max(0)-x.min(0)
    h = y.max(0)-y.min(0)
    i = (w*h).argmin()
    theta = a[i]
    r = rz(theta)[:2,:2]
    proj = xy @ r
    offset = r @ ((proj.max(0)+proj.min(0))/2)
    for _ in range(8):
        r = rz(theta)[:2,:2]
        x,y = ((xy-offset)@r).T
        ex,ey = x-np.copysign(half[0],x),y-np.copysign(half[1],y)
        on_x = abs(ex)<abs(ey)
        err = np.where(on_x,ex,ey)
        weight = np.minimum(1.,.0013/np.maximum(1e-8,abs(err)))
        j = np.array([on_x,~on_x,np.where(on_x,-y,x)])
        a = j*weight
        move = np.linalg.solve(a@j.T+np.eye(3)*1e-7,a@err)
        offset += r@move[:2]
        theta += move[2]
        if move[:2]@move[:2]+.001*move[2]**2 < 1e-14:
            break
    rms = np.sqrt(np.mean(np.minimum(err**2,.006**2)))
    return np.array([*(center[:2]+offset),theta,rms])
