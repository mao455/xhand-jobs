"""C3. A common thumb pad and two independently actuated finger groups."""
import numpy as np

import arm


def grips(width):
    """Width in mm along world y. Return open, two-part and red-only postures.

    Mesh support at a proximal angle of 0.9 rad, total flexion 1.85 rad,
    palm pitch -0.12 rad. With constant total flexion, changing the proximal
    angle moves the pad about 46 mm/rad. Preload changes only the proximal
    angle, so its lever is longer (about 90 mm/rad).
    """
    pad_y = 114.28 + np.array([-0.5, 0., -2.98, -5.96])
    flex = 0.9 + (pad_y - (74.1 + width)) / 46

    def pose(thumb, fingers):
        q = np.empty(12)
        q[:4] = [1.67, 0.1 + thumb / 63, 1.62, 0.]
        q[4::2] = flex + np.asarray(fingers) / 90
        q[5::2] = 1.85 - flex
        return q

    # Positive values are nominal overtravel (mm) absorbed by the servos.
    # Compensate for the reduced reaction on the thumb when blue is dropped.
    return (pose(-7, -8), pose(1.6, [1.3, 3, 3, 1.3]),
            pose(3.64, [1.3, 3, -9, -9]))


def plan(order):
    """Make palm waypoints from fixture coordinates. Work in mm until IK."""
    length, width, height = np.asarray(order['drawings'][0][0][1]) * 1000
    red, blue, green = np.asarray(order['stands']) * 1000
    source = (red[:2] + blue[:2]) / 2
    half_pitch = (blue[0] - red[0]) / 2
    bins = order['bins']
    drop = np.asarray(bins['return'][:2]) * 1000 - [half_pitch, 0]
    pickup = green[:2] - [half_pitch + 1.9, 0]
    goal = np.asarray(bins['goal'][:2]) * 1000

    neutral = arm.rot([-0.12, 0, 0]) @ arm.down
    opened, both, hold = grips(width)
    pivot = np.array([6, 74.1 + width / 2, -95])
    z_ref = red[4] + height - 16
    # Red rolls about the thumb-middle pinch after the second pair opens.
    # Compensate with a wrist rotation about the contact region. Keep that
    # region above green, then slide the last 4.1 mm laterally after descent.
    tilt = 0.54 + 0.009 * (length - 29)
    finish = 0.6 * tilt
    z_green = green[4] + height - 11 - z_ref

    def key(ticks, name, xy, dz, fingers, angle=0.):
        v = np.array([0., angle, 0.])
        palm = np.array([*xy, z_ref + dz]) - arm.rot(v) @ pivot
        return ticks, name, palm / 1000, fingers, v

    return neutral, [
        key(49, 'approach', source, 64, opened),
        key(30, 'descend', source, 0, opened),
        key(8, 'align', source, 0, opened),
        key(21, 'close', source, 0, both),
        key(7, 'secure', source, 0, both),
        key(28, 'lift', source, 52, both),
        key(62, 'carry1', drop, 52, both),
        key(31, 'lower', drop, -26, both),
        key(15, 'blue', drop, -26, hold),
        key(24, 'raise', drop, 39, hold),
        key(51, 'seek', pickup - [6.1, 5], 70, hold, tilt),
        key(33, 'green', pickup - [4.1, 5], z_green, hold, tilt),
        key(12, 'align2', pickup, z_green, hold, tilt),
        key(19, 'close2', pickup, z_green, both, tilt),
        key(6, 'secure2', pickup, z_green, both, tilt),
        key(28, 'lift2', pickup, 45, both, tilt),
        key(62, 'carry2', goal, 45, both, finish),
        key(33, 'place', goal, -19, both, finish),
        key(16, 'release', goal, -19, opened, finish),
        key(38, 'retreat', goal, 94, opened),
        key(51, 'done', goal, 94, opened),
    ]


class Policy:
    streams = ()

    def __init__(self):
        self.i = 0
        self.k = 0

    def step(self, o):
        # Count callbacks, so a delayed decision cannot skip a closing step.
        if self.i == 0 and self.k == 0:
            self.R, self.w = plan(o['order'])
            self.first = np.array(o['cmd'])
            self.goal = arm.ik(self.w[0][2], self.R, self.first)
        if self.i >= len(self.w):
            return self.q, 'done'

        n, phase, p, h, v = self.w[self.i]
        self.k += 1
        s = self.k / n
        s = s * s * (3 - 2 * s)
        if self.i == 0:
            # Free-space joint interpolation from the initial pose.
            q = self.first[:7] + s * (self.goal - self.first[:7])
            fingers = self.first[7:] + s * (h - self.first[7:])
        else:
            _, _, p0, h0, v0 = self.w[self.i - 1]
            target = p0 + s * (p - p0)
            orientation = arm.rot(v0 + s * (v - v0)) @ self.R
            q = arm.ik(target, orientation, self.q)
            fingers = h0 + s * (h - h0)
        self.q = np.concatenate((q, fingers))
        if self.k == n:
            self.i += 1
            self.k = 0
        return self.q, phase
