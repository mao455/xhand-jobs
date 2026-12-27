"""J3 bayonet exchange. SI units. A fresh Policy owns one order.

observe -> remove -> recycle -> survey -> fetch -> install -> withdraw -> done
Invalid localization times out at rest. A tracking fault, a lost pinch, or
clear evidence of a rejected old part outside the tray inhibits the next move.
"""
import numpy as np
from geometry import bbox, planes
from robot import Robot, rz

# Velocity lead for the seven position servos (kd/kp in seconds).
LAG = np.array([92/2600, 110/3000, 70/2100, 60/2000, 18/700, 18/700, 11/500])
PINCHED = frozenset(('float', 'unlock', 'extract', 'transfer', 'lower',
                     'pick', 'carry', 'insert', 'lock', 'seat'))
PRELOAD = 5.0  # nominal normal force in the spring model, not measured


def locate(points, order):
    """Fit horizontal pose of the upright replacement using its four sides."""
    anchor = np.array(order['rack'][:2])
    top = order['rack'][2] + order['cap_center_height'] + order['cap_size'][2]/2
    half = np.array(order['cap_size'][:2])/2
    cloud = np.asarray(points, dtype=float)
    if len(cloud) < 150:
        return None
    nearby = np.linalg.norm(cloud[:, :2] - anchor, axis=1) < .061
    p = cloud[nearby & (cloud[:, 2] < top+.005) & (cloud[:, 2] > top-.057)]
    if len(p) < 150:
        return None
    center, extent, yaw = bbox(p)
    if np.max(abs(extent[:2] - 2*half)) > .009:
        return None
    c = center[:2].copy()
    sides = p[p[:, 2] < top-.003, :2]
    # Ignore the rounded/noisy edges. Solve translation independently along
    # each normal and eliminate it before estimating the common yaw change.
    for _ in range(4):
        ca, sa = np.cos(yaw), np.sin(yaw)
        axes = np.array([[ca, -sa], [sa, ca]])
        x, y = ((sides-c) @ axes).T
        ix = (abs(y) < half[1]-.003) & (abs(abs(x)-half[0]) < .0025)
        iy = (abs(x) < half[0]-.003) & (abs(abs(y)-half[1]) < .0025)
        if min(ix.sum(), iy.sum()) < 15:
            # A face can be edge-on. Retain a complete coarse box only.
            if np.max(abs(extent[:2]-2*half)) > .005:
                return None
            break
        dx = x[ix] - np.sign(x[ix])*half[0]
        dy = y[iy] - np.sign(y[iy])*half[1]
        tx, ty = y[ix] - y[ix].mean(), x[iy] - x[iy].mean()
        da = (dy@ty - dx@tx) / max(tx@tx + ty@ty, 1.e-6)
        c += axes @ [dx.mean() + da*y[ix].mean(), dy.mean() - da*x[iy].mean()]
        yaw += da
    if np.max(abs(c-anchor)) > .012 or abs(yaw) > .49:
        return None
    return np.r_[c, yaw]


class Policy:
    def __init__(self):
        self.robot = Robot()
        self.views = []
        self.stamp = -1.
        self.program = None
        self.stage = 'observe'
        self.remaining = 0
        self.previous = None
        self.lost = 0
        self.misplaced = 0
        self.halted = False

    def observe(self, o):
        if o['stamp'] <= self.stamp:
            return
        self.stamp = o['stamp']
        order = o['order']
        clouds = o['clouds']
        sample = locate(clouds[order['primary']], order)
        if sample is not None:
            self.views.append(sample)
        if self.stage == 'survey':
            old = clouds[order['old']]
            if len(old) >= 100:
                # Every vertex is required inside the 172 mm inner square.
                distances = abs(old[:, :2] - order['recycle'][:2]).max(axis=1)
                if np.median(distances) > .092:
                    self.misplaced += 1

    def sequence(self, job):
        width = job['cap_size'][1]
        # Bring the thumb and opposing supports to similar contact heights.
        pitch = -.10 if width < .042 else -.12
        distal = 1.67 - 7.5*(width-.040)
        self.R, self.offset, pre, touch, dq = planes(
            self.robot, width, pitch=pitch, distal=distal)
        closed = touch + PRELOAD*dq
        socket, tray = np.array(job['socket']), np.array(job['recycle'])
        locked, entry = job['lock'], job['entry']

        def up(p, mm):
            return p + [0., 0., .001*mm]

        # All Cartesian waypoints specify the filter's bottom center. The wrist
        # follows a circle about the filter axis during both quarter turns.
        yield 'approach', 2., up(socket, 100), locked, pre
        yield 'descend', 1.3, socket, locked, pre
        yield 'align', .6, socket, locked, touch
        yield 'grasp', .3, socket, locked, closed
        yield 'float', .25, up(socket, 1.9), locked, closed
        yield 'unlock', 2.6, up(socket, 1.9), entry, closed
        yield 'extract', 1., up(socket, 64), entry, closed
        yield 'transfer', 2.15, up(tray, 64), entry, closed
        yield 'lower', .9, up(tray, 3), entry, closed
        yield 'unload', .3, up(tray, 3), entry, touch
        yield 'open', .5, up(tray, 3), entry, pre
        yield 'clear', 1., up(tray, 100), entry, pre
        self.views.clear()
        yield 'survey', .25, up(tray, 100), entry, pre

        # Survey after clearing the tray. Keep the initial localization if the
        # new cap has become occluded or the new fit is inconsistent.
        if len(self.views) >= 3:
            fresh = np.median(self.views, axis=0)
            if np.all(abs(fresh-self.new) < [.002, .002, .04]):
                self.new = fresh
        rack = np.r_[self.new[:2], job['rack'][2]]
        yaw = self.new[2]
        # Leave clearance for both stops. Relax the grasp at the bottom of
        # the axial play without forcing the core down against the seat.
        finish = locked - .05
        yield 'traverse', 2., up(rack, 100), yaw, pre
        yield 'locate', 1.3, rack, yaw, pre
        yield 'center', .6, rack, yaw, touch
        yield 'grip', .3, rack, yaw, closed
        yield 'pick', 1., up(rack, 64), yaw, closed
        yield 'carry', 2.4, up(socket, 64), entry, closed
        yield 'insert', 1., up(socket, 2.35), entry, closed
        yield 'lock', 3.2, up(socket, 2.35), finish, closed
        yield 'seat', .3, up(socket, .85), finish, closed
        yield 'free', .3, up(socket, .85), finish, touch
        yield 'release', .5, up(socket, .85), finish, pre
        yield 'withdraw', 1., up(socket, 100), finish, pre

    def solve(self, v):
        u = rz(v[3])
        p = v[:3] + [0., 0., self.height] - u@self.offset
        rot = u@self.R
        q = self.robot.ik(p, rot, self.q)
        actual, orientation = self.robot.fk(q)
        if np.linalg.norm(actual-p) > .0004 or np.linalg.norm(orientation-rot) > .003:
            self.halted = True
        return np.r_[q, v[4:]]

    def track(self, o):
        err = np.asarray(o['cmd']) - o['q']
        if np.max(abs(err[:7])) > .12 or np.max(abs(err[7:])) > .15:
            return False
        # With a constant hand command, simultaneous spring deflections give
        # a coarse grasp-presence check independent of delayed vision.
        if self.stage in PINCHED and (err[8] < .002 or err[13]+err[15] < .003):
            self.lost += 1
        else:
            self.lost = 0
        return self.lost < 6

    def stop(self, o):
        self.halted = True
        return np.copy(o['cmd']), 'stop'

    def step(self, o):
        if self.halted or o['t'] >= 72.8:
            return self.stop(o)
        if self.stage == 'done':
            return self.q.copy(), 'done'
        if self.program is None:
            self.observe(o)
            if len(self.views) < 3:
                if o['t'] > 2.:
                    return self.stop(o)
                return np.copy(o['cmd']), 'observe'
            self.new = np.median(self.views, axis=0)
            self.height = o['order']['cap_center_height']
            self.q = np.copy(o['q'])
            self.program = self.sequence(o['order'])
        elif not self.track(o):
            return self.stop(o)
        if self.stage == 'survey':
            self.observe(o)
            if self.misplaced >= 3:
                return self.stop(o)
        if not self.remaining:
            waypoint = next(self.program, None)
            if waypoint is None:
                self.stage = 'done'
                return self.q.copy(), 'done'
            self.stage, duration, xyz, yaw, hand = waypoint
            self.goal = np.r_[xyz, yaw, hand]
            self.remaining = self.length = round(duration*60)
            if self.previous is None:
                self.start = self.q.copy()
                self.approach = self.solve(self.goal)

        # Advance one profile sample per delivered callback, even after a hold.
        self.remaining -= 1
        t = 1 - self.remaining/self.length
        u = t*t*(3-2*t)
        last = self.q
        if self.previous is None:
            self.q = self.start + u*(self.approach-self.start)
        else:
            self.q = self.solve(self.previous + u*(self.goal-self.previous))
        if self.halted:
            return self.stop(o)
        if not self.remaining:
            self.previous = self.goal
        target = self.q.copy()
        target[:7] += 60*LAG*(self.q[:7]-last[:7])
        return target, self.stage
