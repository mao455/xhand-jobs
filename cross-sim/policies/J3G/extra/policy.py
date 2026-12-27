"""J3 bayonet exchange. SI units. A fresh Policy owns one order.

observe -> remove -> recycle -> survey -> fetch -> install -> withdraw -> done
Invalid localization times out at rest. A tracking fault, a lost pinch, or
clear evidence of a rejected old part outside the tray inhibits the next move.
"""
import numpy as np
from geometry import planes
from j3_vision import locate, offset_xy
from robot import Robot, rz

# Velocity lead for the seven position servos (kd/kp in seconds).
LAG = np.array([92/2600, 110/3000, 70/2100, 60/2000, 18/700, 18/700, 11/500])
PINCHED = frozenset(('float', 'unlock', 'extract', 'transfer', 'lower',
                     'pick', 'carry', 'insert', 'lock', 'seat'))
PRELOAD = 5.0  # nominal normal force in the spring model, not measured


class Policy:
    def __init__(self):
        self.robot = Robot()
        self.views = []
        self.biases = []
        self.stamp = -1.
        self.program = None
        self.stage = 'observe'
        self.remaining = 0
        self.previous = None
        self.lost = 0
        self.misplaced = 0
        self.halted = False
        self.hand_load = []
        self.extra_z = 0.
        self.raise_ticks = 0
        self.unloaded = 0

    def observe(self, o):
        if o['stamp'] <= self.stamp:
            return
        self.stamp = o['stamp']
        order = o['order']
        clouds = o['clouds']
        sample = locate(clouds[order['primary']], order)
        if sample is not None:
            if self.stage == 'observe':
                bias = offset_xy(clouds[order['old']], order)
                self.biases.append(bias)
            else:
                bias = self.bias
            sample[:2] -= bias
            self.views.append(sample)
        if self.stage == 'survey':
            old = clouds[order['old']]
            if len(old) >= 100:
                # Every vertex is required inside the 172 mm inner square.
                distances = abs(old[:, :2] - order['recycle'][:2]).max(axis=1)
                if np.median(distances) > .092:
                    self.misplaced += 1

    def sequence(self, job):
        """Yield stage, control samples, bottom center, yaw and 12 hand angles."""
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
        yield 'approach', 57, up(socket, 100), locked, pre
        yield 'descend', 39, socket, locked, pre
        yield 'align', 23, socket, locked, touch
        yield 'grasp', 14, socket, locked, closed
        yield 'float', 12, up(socket, 1.9), locked, closed
        yield 'unlock', 139, up(socket, 1.9), entry, closed
        yield 'extract', 39, up(socket, 64), entry, closed
        yield 'transfer', 89, up(tray, 64), entry, closed
        yield 'lower', 48, up(tray, 3), entry, closed
        yield 'unload', 14, up(tray, 3), entry, touch
        yield 'open', 20, up(tray, 3), entry, pre
        yield 'clear', 38, up(tray, 100), entry, pre
        self.views.clear()
        yield 'survey', 14, up(tray, 100), entry, pre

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
        finish = locked - 0.036
        yield 'traverse', 84, up(rack, 100), yaw, pre
        yield 'locate', 42, rack, yaw, pre
        yield 'center', 24, rack, yaw, touch
        yield 'grip', 14, rack, yaw, closed
        yield 'pick', 39, up(rack, 64), yaw, closed
        yield 'carry', 114, up(socket, 64), entry, closed
        yield 'insert', 53, up(socket, 2.35), entry, closed
        yield 'lock', 189, up(socket, 2.35), finish, closed
        yield 'seat', 16, up(socket, .85), finish, closed
        yield 'free', 15, up(socket, .85), finish, touch
        yield 'release', 21, up(socket, .85), finish, pre
        yield 'withdraw', 41, up(socket, 100), finish, pre

    def relieve(self, o):
        """Detect unloading at the thumb distal joint relative to free carry.

        A sustained reduction during the turn suggests that the core rubs the
        floor. Extend a short, bounded lift while this evidence persists.
        Retain the offset through release to avoid pushing the cap down.
        """
        spring = o['cmd'][9] - o['q'][9]
        if self.stage == 'carry':
            self.hand_load.append(spring)
        if self.stage == 'insert' and self.remaining == 0:
            self.reference = np.median(self.hand_load)
        if self.stage == 'lock':
            low = spring < min(.0016, self.reference-.00125)
            self.unloaded = self.unloaded+1 if low else 0
            if self.unloaded >= 2:
                self.raise_ticks = 7
            if self.raise_ticks > 0:
                self.extra_z = min(.0024, self.extra_z+.000060)
                self.raise_ticks -= 1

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
        if self.halted or not np.isfinite(o['q']).all():
            return self.stop(o)
        if self.stage == 'done':
            return self.q.copy(), 'done'
        if o['t'] >= 72.8:
            return self.stop(o)
        if self.program is None:
            self.observe(o)
            # Require three consistent independent exposures before moving.
            if o['t'] > 2.:
                return self.stop(o)
            if len(self.views) < 3:
                return np.copy(o['cmd']), 'observe'
            recent = np.asarray(self.views[-3:])
            center = np.median(recent, axis=0)
            if np.any(abs(recent-center) > [.002, .002, .04]):
                return np.copy(o['cmd']), 'observe'
            self.new = center
            self.bias = np.median(self.biases[-3:], axis=0)
            self.height = o['order']['cap_center_height']
            self.q = np.copy(o['q'])
            self.program = self.sequence(o['order'])
        elif not self.track(o):
            return self.stop(o)
        if self.stage == 'survey':
            self.observe(o)
            if self.misplaced >= 3:
                return self.stop(o)
        self.relieve(o)
        if not self.remaining:
            waypoint = next(self.program, None)
            if waypoint is None:
                self.stage = 'done'
                return self.q.copy(), 'done'
            self.stage, steps, xyz, yaw, hand = waypoint
            self.goal = np.r_[xyz, yaw, hand]
            self.remaining = self.length = steps
            if self.previous is None:
                self.start = self.q.copy()
                self.approach = self.solve(self.goal)

        # Advance one profile sample per delivered callback, even after a hold.
        self.remaining -= 1
        t = 1 - self.remaining/self.length
        u = t*t*(3-2*t)
        if self.stage in ('unlock', 'lock', 'transfer', 'carry', 'insert', 'pick', 'extract', 'lower'):
            # Constant speed between symmetric smooth acceleration ramps.
            ramp = .18
            s = min(t, 1.-t)
            if s < ramp:
                x = s/ramp
                u = ramp*x**3*(1.-.5*x)/(1.-ramp)
            else:
                u = (s-.5*ramp)/(1.-ramp)
            if t > .5:
                u = 1.-u
        last = self.q
        if self.previous is None:
            self.q = self.start + u*(self.approach-self.start)
        else:
            point = self.previous + u*(self.goal-self.previous)
            point[2] += self.extra_z
            self.q = self.solve(point)
        if self.halted:
            return self.stop(o)
        if not self.remaining:
            self.previous = self.goal
        target = self.q.copy()
        target[:7] += 60*LAG*(self.q[:7]-last[:7])
        return target, self.stage
