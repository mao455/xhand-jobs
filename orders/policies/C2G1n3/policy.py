"""C2 paired transfer using a common thumb and two independent clamp fingers."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

CONFIG = json.loads((Path(__file__).parent / 'bundle' / 'geometric.json').read_text())
ANCHORS = np.array(CONFIG['anchors'])
AXES = np.array(CONFIG['axes'])
LINKS = np.diff(np.vstack((np.zeros(3), ANCHORS, CONFIG['palm'])), axis=0)
PALM_FRAME = np.array(CONFIG['rotation'])


def grasp(width):
    """Interpolate between the three bench widths, in metres at the interface."""
    u = float(np.clip((1000 * width - 36) / 2, 0., 2.))
    j = min(int(u), 1)
    a, b = CONFIG[str(36+2*j)], CONFIG[str(38+2*j)]
    def interpolate(key):
        left, right = np.array(a[key]), np.array(b[key])
        return left + (right-left)*(u-j)
    return (np.array(a['orientation']), interpolate('offset'),
            interpolate('ready'), interpolate('hold'))


def inverse(q, p, frame):
    """Local damped least-squares IK from the previous arm reference."""
    q = q.copy()
    for _ in range(16):
        motion = Rotation.from_rotvec(q[:, None] * AXES).as_matrix()
        rotations = np.empty((8, 3, 3))
        rotations[0] = np.eye(3)
        for i in range(7):
            rotations[i+1] = rotations[i] @ motion[i]
        joints = np.cumsum(np.einsum('ijk,ik->ij', rotations, LINKS), axis=0)
        orientation = rotations[-1] @ PALM_FRAME
        twist = Rotation.from_matrix(frame @ orientation.T).as_rotvec()
        error = np.concatenate((p - joints[-1], twist))
        if error @ error < 1e-17:
            break
        axes = np.einsum('ijk,ik->ij', rotations[:7], AXES)
        j = np.hstack((np.cross(axes, joints[-1]-joints[:7]), axes)).T
        update = j.T @ np.linalg.solve(j @ j.T + 1.e-6 * np.eye(6), error)
        q += update / max(1., np.max(np.abs(update)) / .24)
    return q


class Policy:
    streams = ()

    def __init__(self):
        self.program = None

    def program_for(self, o):
        order = o['order']
        stands = np.array(order['stands'])
        dim = order['drawings'][0][0][1]
        frame, offset, ready, hold = grasp(dim[1])
        pair = stands.mean(axis=0)
        pick = np.array([pair[0], pair[1], pair[4]+dim[2]/2]) + offset
        hover = pick + [0, 0, .110]
        scan = pick + [0, order['scan'][1]-pair[1], .065]
        q = np.array(o['q'], dtype=float)
        p = hover
        approach = np.concatenate((inverse(q[:7], hover, frame), ready))
        for i in range(54):
            s = (i+1)/54
            yield q + (approach - q) * (s*s*(3-2*s)), 'approach'
        q = approach

        # Advance one waypoint per callback. A late decision lengthens the
        # segment without skipping any part of the closing/opening motion.
        def move(name, n, dest=None, fingers=None, pitch=0.):
            nonlocal p, q, frame
            a, h = q[:7], q[7:]
            for i in range(n):
                s = (i+1)/n
                f = s*s*(3-2*s)
                if dest is not None:
                    attitude = frame
                    if pitch:
                        attitude = Rotation.from_rotvec([0., f*pitch, 0.]).as_matrix() @ frame
                    a = inverse(a, p+(dest-p)*f, attitude)
                if fingers is not None:
                    q = np.concatenate((a, h+(fingers-h)*f))
                elif dest is not None:
                    q = np.concatenate((a, h))
                yield q, name
            if dest is not None:
                p, frame = dest, attitude

        yield from move('align', 9)
        yield from move('descend', 52, pick)
        yield from move('settle', 10)
        yield from move('clamp', 19, fingers=hold)
        yield from move('preload', 7)
        yield from move('lift', 37, pick+[0, 0, .065])
        yield from move('transport', 65, scan)
        while not self.events['registered'] or self.events['inspect'] is None:
            yield q, 'register'
        # C2 loads stands in the same order as colors. The left finger of
        # the pair is the middle finger (hand coordinate 6), the right is 8.
        first = order['colors'].index(self.events['inspect'])
        second = 1-first
        finger = [6 if x < pair[0] else 8 for x in stands[:, 0]]

        def over(name, idx, height):
            x, y, _, _, z, _ = order['bins'][name]
            # Leave space for the retained sample to roll after landing.
            # The direction depends on the finger that held it. Keep the
            # first drop centred because it can tip either way.
            if name == 'release':
                x += -.016 if finger[idx] == 6 else .016
            return np.array([x+pair[0]-stands[idx, 0], y, z+dim[2]/2+height])+offset

        test = over('test', first, .083)
        release = over('release', second, .046)
        # The ring finger side tends to spin outward on release. Pre-rotate
        # around the nominal sample centre while crossing above the bin walls.
        pitch = 0.
        if finger[second] == 8:
            pitch = -.32
            pivot = offset + [pair[0]-stands[second, 0], 0, 0]
            release += Rotation.from_rotvec([0., pitch, 0.]).apply(pivot) - pivot
        # Unload only one side at test. Small thumb relief compensates for
        # the lost opposing force while preserving preload on the other side.
        single = hold.copy()
        single[finger[first]] -= .19
        single[1] -= .019
        opened = single.copy()
        opened[finger[second]] -= .16
        opened[1] -= .09

        yield from move('to_test', 82, test)
        yield from move('steady', 11)
        yield from move('inspect', 15, fingers=single)
        yield from move('separate', 12)
        yield from move('raise', 30, test+[0, 0, .05])
        yield from move('retain', 43)
        yield from move('cross', 88, release+[0, 0, .087], pitch=pitch)
        yield from move('lower', 42, release)
        yield from move('steady', 10)
        yield from move('release', 16, fingers=opened)
        yield from move('settle', 20)
        yield from move('withdraw', 54, release+[0, 0, .14])
        while True:
            yield q, 'done'

    def step(self, o):
        self.events = o['events']
        if self.program is None:
            self.program = self.program_for(o)
        return next(self.program)
