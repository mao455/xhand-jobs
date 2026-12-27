"""Local policy for a three-sided scoop with a 24 mm square handle."""
from itertools import permutations

import numpy as np

from robot import Robot, DOWN, rx, ry


# Static fit of the thumb, middle and ring pads. See development/design.py.
# LOAD maps a nominal squeeze in N to increments of the position servos.
CONTACT = np.array([1.595, .38, .782, 0., .13, .13, 1.32556241, .15443759,
                    1.27620195, .20379805, .13, .13])
LOAD = np.array([.00072126, .00537254, .00415190, 0., 0., 0., .00254106,
                 .00175442, .00254813, .00174984, 0., 0.])
OPEN = CONTACT - 5 * LOAD
GRIP = CONTACT + 5 * LOAD
# Palm to object origin expressed in the desired scoop frame (+x to handle).
OFFSET = np.array([-.010, .05230840, -.14264504])
WRIST = rx(-.44) @ DOWN
CLEAR_Z = .115


def identify(obs):
    """Match the handle drawing, then resolve colours by joint RGB/mask votes."""
    # The square shaft is the longest box in the drawing.
    shaft = np.sort(max((size for _, size in obs['order']['drawings'][0]), key=max)) * .5
    parts = [g for g in obs['geometry']
             if any(np.max(abs(np.sort(b['half']) - shaft)) < 1e-5
                    for b in g['boxes'])]
    if len(parts) != 3:
        return None
    rgb, mask = np.asarray(obs['rgb']), np.asarray(obs['mask'])
    counts = []
    for g in parts:
        pix = rgb[mask == g['id']].astype(float)
        counts.append(((pix - pix.mean(1, keepdims=True)) > 40).sum(0))
    # One-to-one assignment can identify a hidden scoop by elimination.
    scores = sorted((sum(counts[i][c] for c, i in enumerate(perm)), perm)
                    for perm in permutations(range(3)))
    if scores[-1][0] - scores[-2][0] < 10:
        return None
    return {colour: parts[i]['id']
            for colour, i in zip(('red', 'green', 'blue'), scores[-1][1])}


def smooth(u):
    """Unit quintic with zero end velocities and accelerations."""
    return u**3 * (10 + u * (-15 + 6*u))


class Policy:
    streams = ('geometry', 'mask', 'rgb')

    def __init__(self):
        self.robot = Robot()
        self.ids = None
        self.motion = None

    def pose(self, name):
        g = self.parts[self.ids[name]]
        return np.array(g['p'], dtype=float), np.array(g['R'], dtype=float)

    def placed(self, name):
        """Conservative footprint check for a single scoop resting on the floor."""
        p, orient = self.pose(name)
        tray = self.bins['source' if name == 'green' else name]
        local, half = self.shapes[name]
        centers = p + local @ orient.T
        radii = half @ abs(orient.T)
        inside = np.all(abs(centers[:, :2] - tray[:2]) + radii[:, :2]
                        <= np.asarray(tray[2:4]) * .5 + .0005)
        bottom = (centers[:, 2] - radii[:, 2]).min()
        return inside and abs(bottom - tray[4]) < .0008

    def wait(self, n, phase):
        for _ in range(n):
            yield self.cmd, phase

    def joints(self, goal, n, phase):
        start = self.cmd
        for i in range(1, n+1):
            self.cmd = start + (goal-start) * smooth(i/n)
            yield self.cmd, phase

    def arm(self):
        basis = self.yaw @ ry(self.tilt)
        return self.robot.ik(self.point - basis @ OFFSET, basis @ WRIST, self.cmd)

    def move(self, goal, n, phase, tilt=0.):
        start, angle = self.point, self.tilt
        for i in range(1, n+1):
            u = smooth(i/n)
            self.point = start + u * (goal-start)
            self.tilt = angle + u * (tilt-angle)
            self.cmd = np.concatenate([self.arm(), self.cmd[7:]])
            yield self.cmd, phase

    def transfer(self, name):
        center, orient = self.pose(name)
        axis = orient[:2, 0]
        a, b = axis / np.linalg.norm(axis)
        self.yaw = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1.]])
        self.tilt = 0.
        above = np.array([*center[:2], CLEAR_Z])
        self.point = above
        qa = self.arm()
        # Use joint interpolation only while the open hand is well above the trays.
        n = max(72, int(55 * max(abs(qa - self.cmd[:7]))))
        yield from self.joints(np.r_[qa, OPEN], n, name+'_approach')
        yield from self.wait(15, name+'_align')
        yield from self.move(center, 66, name+'_descend')
        yield from self.wait(20, name+'_settle')
        yield from self.joints(np.r_[self.cmd[:7], GRIP], 21, name+'_close')
        yield from self.wait(12, name+'_grip')
        yield from self.move(above, 55, name+'_lift')
        yield from self.wait(8, name+'_verify')
        if np.linalg.norm(self.pose(name)[0] - above) > .025:
            # A missed pick must not start a loaded transit. Reobserve from above.
            yield from self.joints(np.r_[self.cmd[:7], OPEN], 18, name+'_ungrip')
            yield from self.wait(36, name+'_retry')
            return

        tray = self.bins['source' if name == 'green' else name]
        end = np.array([*tray[:2], CLEAR_Z])
        yield from self.move(end, 110, name+'_carry')
        yield from self.wait(14, name+'_measure')
        p, orient = self.pose(name)
        if np.linalg.norm(p-end) < .025:
            # The blade sags slowly during transport. Undo measured pitch plus
            # the predicted drift over the remaining part of the descent.
            tilt = np.clip(1.35 * np.arcsin(np.clip(orient[2, 0], -1, 1)), -.12, .12)
            low = end.copy()
            low[:2] -= np.clip(p[:2]-end[:2], -.004, .004)
            low[2] = tray[4] + .019
            yield from self.move(low, 55, name+'_lower', tilt)
            yield from self.wait(14, name+'_land')
        yield from self.joints(np.r_[self.cmd[:7], OPEN], 18, name+'_open')
        yield from self.wait(16, name+'_release')
        yield from self.move(end, 48, name+'_retreat')
        yield from self.wait(30, name+'_check')

    def quiet(self, reference):
        for name, (p0, r0) in reference.items():
            p, r = self.pose(name)
            if np.linalg.norm(p-p0) > .0002 or np.linalg.norm(r-r0) > .002:
                return False
        return True

    def execute(self):
        # Re-evaluate the latest exposed poses after each withdrawal. No blue
        # motion can start before the workcell has acknowledged the red scoop.
        while True:
            if not self.placed('red'):
                yield from self.transfer('red')
            elif not self.first:
                yield self.cmd, 'await_first'
            elif not self.placed('blue'):
                yield from self.transfer('blue')
            elif not self.placed('green'):
                yield from self.transfer('green')
            else:
                # An extra quiet observation window after withdrawal. If a
                # scoop moves out again, return to the placement checks.
                ref = {k: self.pose(k) for k in self.ids}
                for _ in range(36):
                    yield self.cmd, 'inspect'
                    if not self.quiet(ref):
                        break
                else:
                    if all(self.placed(k) for k in self.ids):
                        return

    def step(self, o):
        if self.ids is None:
            self.cmd = np.array(o['cmd'], dtype=float)
            if o['geometry'] is None or o['rgb'] is None or o['mask'] is None:
                return self.cmd, 'wait'
            self.ids = identify(o)
            if self.ids is None:
                return self.cmd, 'observe'
            self.bins = o['order']['bins']
            self.shapes = {}
            for name, drawing in zip(o['order']['colors'], o['order']['drawings']):
                boxes = np.asarray(drawing)
                self.shapes[name] = boxes[:, 0], boxes[:, 1] * .5
            self.motion = self.execute()
        self.parts = {g['id']: g for g in o['geometry']}
        self.first = o['events']['first']
        return next(self.motion, (self.cmd, 'done'))
