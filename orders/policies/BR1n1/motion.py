"""Joint interpolation in free space and Cartesian approach/transfer trajectories."""
import numpy as np
from robot import rx, rz, DOWN


def grip():
    # Finger coordinates calibrated from support vertices in the palm frame.
    pre = np.array([1.7, -.41104844, 1.68, 0, .25, .32, 1.710215, .054785,
                    1.655456, .109544, .22, .35])
    con = np.array([1.7, -.36684961, 1.68, 0, .25, .32, 1.764167, .000833,
                    1.708673, .056327, .22, .35])
    # J^T times a unit inward load, divided by the position servo gains.
    dq = np.array([.00017364, .00383132, .00192862, 0, 0, 0, .00246320,
                   .00168967, .00248754, .00168967, 0, 0])
    return dict(pitch=-.105, off=np.array([.006, .060, -.116898]),
                pre=pre, con=con, hold=con + 6*dq)


def smooth(t):
    return t*t*(3-2*t)


Z = np.array([0., 0., 1.])
RATE = np.array([.04]*7 + [.07]*12)


class Path:
    def __init__(self, robot, q):
        self.r = robot
        self.q = q.copy()

    def joint(self, q, time, phase):
        n = max(round(time*60), int(1.6*np.max(np.abs(q-self.q)/RATE))+1)
        start = self.q.copy()
        for i in range(1, n+1):
            self.q = start + smooth(i/n)*(q-start)
            yield self.q, phase

    def line(self, p, time, phase):
        n = round(time*60)
        start = self.pos
        for i in range(1, n+1):
            self.pos = start + smooth(i/n)*(p-start)
            arm = self.r.ik(self.pos, self.R, self.q)
            self.q = np.r_[arm, self.q[7:]]
            yield self.q, phase

    def wait(self, time, phase):
        for _ in range(round(60*time)):
            yield self.q, phase

    def space_lanes(self, source, forward):
        # On the separated control layout both gaps are too small for the
        # thumb. Use the middle fingertip to offset the loose green scoop.
        h = np.array([.30, .10, .20, 0., .25, .32, 1.47, .01, .26, .25, .22, .35])
        center = np.r_[source[:2], source[4]]
        self.R = DOWN
        x, start, end = (-.038, -.004, .046) if forward else (.016, .035, .005)
        p = center + np.array([x+.004, start-.1165, .115])
        self.pos = p+.115*Z
        arm = self.r.ik(self.pos, self.R, self.q)
        yield from self.joint(np.r_[arm, h], 1.35, 'space_above')
        yield from self.line(p, .95, 'space_insert')
        p[1] += end-start
        yield from self.line(p, .68, 'space_push')
        yield from self.line(p+.115*Z, .95, 'space_clear')

    def deliver(self, xyz, angle, goal, hand=None, x=.021, dy=0, place=.022):
        h = grip() if hand is None else hand
        U = rz(angle)
        self.R = U @ rx(h['pitch']) @ DOWN
        # Frame x follows the finger row. The crossed scoop points along -x.
        if abs(np.sin(angle)) > .7:
            x = -x
        # Reference plane 2.8 mm above the lower face of the 24 mm shaft.
        off = U @ (np.array([x, dy, -.012+.0028])-h['off'])
        p = xyz+off
        top = p+Z*(.126-xyz[2])
        dst = goal+off
        if self.q[6] < -1.0 and angle < -.8:
            half = self.r.ik([.394, -.101, .265], rz(-np.pi/2) @ rx(h['pitch']) @ DOWN, self.q)
            yield from self.joint(np.r_[half, h['pre']], 1.2, 'orient')
        self.pos = top
        arm = self.r.ik(top, self.R, self.q)
        yield from self.joint(np.r_[arm, h['pre']], 1.1, 'above')
        yield from self.line(p+Z*.016, .78, 'descend')
        yield from self.line(p, .40, 'insert')
        yield from self.wait(.18, 'align')
        yield from self.joint(np.r_[self.q[:7], h['con']], .26, 'contact')
        yield from self.joint(np.r_[self.q[:7], h['hold']], .24, 'load')
        yield from self.wait(.12, 'grip')
        yield from self.line(top, .83, 'lift')
        yield from self.line(dst+.126*Z, 1.75, 'carry')
        yield from self.line(dst+Z*place, .86, 'lower')
        yield from self.wait(.12, 'settle')
        yield from self.joint(np.r_[self.q[:7], h['pre']], .25, 'release')
        yield from self.wait(.16, 'free')
        yield from self.line(dst+.13*Z, .8, 'clear')
        yield from self.wait(.38, 'rest')
