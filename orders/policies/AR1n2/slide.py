"""Reposition stock using the thumb on its upper surface. SI units."""
import numpy as np
from robot import rx, rz, DOWN
from grasp import solve, along

THUMB = np.array([1.65, .25, .15, 0, .2, .3, .2, .3, .2, .3, .2, .3])
PAD = np.array([.0042, .0286, -.148])


def line(xy, vec, z0, z1, yaw, seed=None, n=6):
    R = rz(yaw)
    orientation = R @ rx(-.2) @ DOWN
    out = []
    for u in np.linspace(0, 1, n):
        p = np.r_[xy + vec*u, z0 + (z1-z0)*u] - R @ PAD
        seed = solve(p, orientation, seed)
        out.append(seed)
    return np.array(out)


def slide(xy, direction, top, dep=.003, offset=.008, yaw=0, dist=.043):
    # dep is the displacement command into a compliant contact.
    start = xy - offset*direction
    delta = direction*dist
    a = line(start, 0, .125, top+.006, yaw, n=9)
    b = line(start, 0, top+.006, top-dep, yaw, a[-1])
    c = line(start, delta, top-dep, top-dep, yaw, b[-1])
    d = line(start+delta, 0, top-dep, .125, yaw, c[-1], n=9)
    return [np.r_[a[0], THUMB], along(a, THUMB, 42), along(b, THUMB, 22),
            along(c, THUMB, 42), along(d, THUMB, 42)]
