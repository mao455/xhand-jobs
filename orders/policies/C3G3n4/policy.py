"""C3. One thumb bridges the two inside edges, with independent opposing fingers.

The arm moves in a fixed orientation after approach. Planner lengths are mm.
Only the public observation is used. No dynamics model runs in the controller.
"""
from collections import deque

import numpy as np

from robot import Robot, DOWN, rx

PALM = rx(-.10) @ DOWN
# Thumb support point relative to wrist in the above attitude. Shifted 10 mm
# up the workpiece from its centre to limit rotation about the pinch axis.
THUMB_X = 6.
THUMB_Y = 73.206
CONTACT_Z = -96.422
GRASP_HEIGHT = 10.
NOMINAL_FORCE = 4.4
INDEX_BIAS = .056
GREEN_CLEARANCE = 1.9
GREEN_HEIGHT = 4.


def hand_targets(width):
    """Calibrated against the collision hulls. See fit.py & development notes."""
    d = width - 38.
    # Keep the distal orientation as proximal flexion varies with jaw spacing.
    flex = (np.array([1.156787, 1.166147, 1.109536, 1.051685])
            - d * np.array([.01885, .01879, .01916, .01963]) - .000065*d*d)
    touch = np.empty(12)
    touch[:4] = 1.67, .05, 1.62, .035
    touch[4::2], touch[5::2] = flex, 1.57 - flex

    opened = touch.copy()
    opened[1] -= .145
    opened[4::2] -= .11

    # Approximate joint preload from J^T f / kp. Index supplies a third
    # contact on red, so red does not swing into the empty pad at exchange.
    pair = touch.copy()
    pair[:3] += NOMINAL_FORCE * np.array([.00033, .00670, .00073])
    pair[4] += INDEX_BIAS
    pair[6:10] += NOMINAL_FORCE * np.array([.00475, .00303, .00467, .00303])
    pair[10] -= .08

    red_only = pair.copy()
    red_only[8:] = opened[8:]
    red_only[1] -= .006
    return opened, pair, red_only


class Policy:
    streams = ('geometry',)

    def __init__(self):
        self.robot = Robot()
        self.seq = None
        self.history = deque(maxlen=16)

    def identify(self, stands):
        # All parts are identical. Associate each with its own feed post before
        # making contact and keep that anonymous ID through the entire job.
        geom = self.obs['geometry']
        self.ids = []
        for stand in stands:
            centre = np.array([*stand[:2], stand[4]+self.half[2]])
            part = min(geom, key=lambda g: np.linalg.norm(np.array(g['p'])*1000 - centre))
            self.ids.append(part['id'])

    def poses(self):
        by_id = {g['id']: g for g in self.obs['geometry']}
        return [(np.array(by_id[j]['p'])*1000, np.array(by_id[j]['R']).reshape(3, 3))
                for j in self.ids]

    def in_grasp(self, pose):
        """Part pose relative to the grasp centre, evaluated at exposure time."""
        stamp = self.obs['stamp']
        _, q = min(self.history, key=lambda row: abs(row[0]-stamp))
        p, R = self.robot.fk(q)
        transform = PALM @ R.T
        return transform @ (pose[0] - p*1000) - self.off, transform @ pose[1]

    def move(self, label, steps, x=None, h=None, q=None, wrist_window=None):
        # One interpolation increment per decision. A late call lengthens the
        # motion instead of trying to catch up with a large target jump.
        x0, h0, q0 = self.x, self.h, self.arm
        if h is None:
            h = h0
        for j in range(1, steps+1):
            s = j / steps
            u = s*s*(3-2*s)
            if q is not None:
                self.arm = q0 + (q-q0)*u
            elif x is not None:
                travel = u
                if wrist_window is not None:
                    begin, end = wrist_window
                    t = min(1., max(0., (j-begin)/(end-begin)))
                    travel = t*t*(3-2*t)
                self.arm = self.robot.ik((x0 + travel*(x-x0))*.001, PALM, self.arm)
            yield np.concatenate((self.arm, h0 + u*(h-h0))), label
        if x is not None:
            self.x = x
        self.h = h

    def green_target(self):
        red, _, (green, Rg) = self.poses()
        r, Rr = self.in_grasp(red)
        # Project both boxes onto x. Account for the red piece's rotation
        # since blue was released. Keep the green edge on the thumb pad.
        right = r[0] + np.abs(Rr[0]) @ self.half
        along_x = np.abs(Rg[0]) @ self.half
        dx = np.clip(right + along_x + 2.15, self.half[0]+5.6, self.half[0]+6.6)
        return green - self.off + [-dx, -GREEN_CLEARANCE, GREEN_HEIGHT]

    def cycle(self):
        job = self.obs['order']
        self.half = np.array(job['drawings'][0][0][1])*500
        self.identify(np.array(job['stands'])*1000)
        (red, _), (blue, _), (green, _) = self.poses()
        rb, goal = (np.array(job['bins'][key])*1000 for key in ('return', 'goal'))
        hx, hy, hz = self.half
        opened, pair, red_only = hand_targets(2*hy)
        self.off = np.array([THUMB_X, THUMB_Y+hy, CONTACT_Z-GRASP_HEIGHT])
        start = (red+blue)/2 - self.off
        dz = np.array([0., 0., 75.])
        self.x = start+dz
        self.h = np.array(self.obs['cmd'][7:])
        self.arm = np.array(self.obs['cmd'][:7])
        q = self.robot.ik(self.x*.001, PALM, self.arm)
        move = self.move
        yield from move('approach', 36, h=opened, q=q)
        yield from move('descend', 36, start)
        yield from move('align', 9)
        yield from move('grasp_pair', 27, h=pair)
        yield from move('settle', 7)
        yield from move('lift', 33, start+[0, 0, 46])

        # Blue over the centre of return. Leave room below red throughout.
        ret = np.array([rb[0]-hx-1.5, rb[1], rb[4]+hz+25]) - self.off
        yield from move('carry_RB', 79, np.array([*ret[:2], self.x[2]]))
        yield from move('lower_blue', 34, ret)
        yield from move('pause_blue', 9)
        # Unload the ring finger first. Separate red and thumb from blue
        # laterally during its short fall, before the tray takes its weight.
        yield from move('release_blue', 20, ret+[-21, -4, 0], red_only,
                        wrist_window=(5, 16))
        yield from move('raise_red', 39, ret+[0, 0, 88])

        # Descend with y clearance at the thumb. Translate the wrist as the
        # ring finger closes to avoid pushing the new piece off its post.
        above = green - self.off + [-hx-6., -GREEN_CLEARANCE, GREEN_HEIGHT] + dz
        yield from move('to_green', 60, above)
        pick = self.green_target()
        yield from move('lower_red', 39, pick)
        yield from move('pause_green', 9)
        yield from move('close_green', 24, pick+[0, GREEN_CLEARANCE, 0], pair)
        yield from move('seat_green', 6)
        yield from move('lift_RG', 30, self.x+[0, 0, 45])

        # Use the lower of the two measured bottoms to limit the drop.
        poses = self.poses()
        parts = (self.in_grasp(poses[j]) for j in (0, 2))
        low = min(p[2]-np.abs(R[2]) @ self.half for p, R in parts)
        release_z = goal[4] + 11 - np.clip(low, -hz-11, -hz)
        finish = np.array([*goal[:2], release_z]) - self.off
        yield from move('carry_RG', 72, np.array([*finish[:2], self.x[2]]))
        yield from move('lower_RG', 34, finish)
        yield from move('pause_goal', 9)
        yield from move('release_RG', 23, h=opened)
        yield from move('withdraw', 40, finish+[0, 0, 120])
        yield from move('settled', 25)
        while True:
            yield np.concatenate((self.arm, self.h)), 'done'

    def step(self, o):
        self.obs = o
        self.history.append((o['t'], np.array(o['q'])))
        if self.seq is None:
            if not o.get('geometry'):
                return o['cmd'], 'observe'
            self.seq = self.cycle()
        return next(self.seq)
