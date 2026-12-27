"""C2 two independent pinches, in metres and radians.

observe -> approach -> pinch -> lift (one re-seat if needed) -> scan -> read
-> test -> check floor and motion -> release -> withdraw -> check both -> done.
A failed bounded verification exits by stop. No simulator state in the policy.
"""
import numpy as np
from robot import Robot, rx, ry, rz, DOWN

# Calibration at 38 mm width. Each MCP derivative is in metres/radian.
TOUCH = np.array([.43633, 1.52972, .19373, 1.32643])
JAC = np.array([.0668, -.0647, .060, -.0664])
PAD_X = np.array([-.0177, -.0203, .0174, .0205])
SIDES = np.array([1., -1., 1., -1.])
A = rz(-.203) @ ry(.085) @ rx(-.45)
ORIENT = A @ DOWN
PALM = np.array([.0025, -.009, .062]) - A @ [.005, .106, -.0065]
UP = np.array([0., 0., 1.])


def smooth(x):
    return x*x*(3-2*x)


class Policy:
    streams = ('geometry', 'clouds')

    def __init__(self):
        self.robot = Robot()
        self.program = None
        self.obs = None

    def acquire(self, o):
        order = o['order']
        fixtures = np.array(order['stands'])
        self.center = center = fixtures[:, :2].mean(0)
        parts = [g for g in o['geometry'] if
                 np.linalg.norm(np.asarray(g['p'])[:2]-center) < .03
                 and g['p'][2] > fixtures[0, 4]]
        if len(parts) != 2:
            return False
        parts.sort(key=lambda g: g['p'][0])
        self.ids = [g['id'] for g in parts]
        self.colors = list(order['colors'])
        # Associate anonymous poses to surface colors before the fingers occlude them.
        votes = 0
        for i, name in enumerate(self.colors):
            cloud = np.asarray(o['clouds'][name])
            if len(cloud):
                side = cloud[:, 0] - center[0]
                votes += (2*i-1)*int(np.sign(side[np.abs(side) > .003]).sum())
        if votes < 0:
            self.colors.reverse()
        self.order = order
        self.size = np.array(order['drawings'][0][0][1])
        self.bottom = fixtures[0, 4]
        self.top = self.bottom + self.size[2]
        return True

    def poses(self):
        by_id = {g['id']: g for g in self.obs['geometry']}
        pair = [by_id[k] for k in self.ids]
        return np.array([g['p'] for g in pair]), np.array([g['R'] for g in pair])

    def fingers(self, preload):
        # First-order adjustment of each pad for size, loading offset and yaw.
        p, rot = self.poses()
        dx = PAD_X + self.center[0] - np.repeat(p[:, 0], 2)
        dy = np.repeat(p[:, 1]-self.center[1], 2) + np.repeat(rot[:, 1, 0], 2)*dx
        face = SIDES*(self.size[1]*.5-.019) + dy
        touch = TOUCH - face / abs(JAC)
        grip = np.array([.30, .10, .25, .12, 0, .8, 0, .01, 0, 1.07, 0, .01])
        opened, closed = grip.copy(), grip.copy()
        opened[4::2] = touch - .006/JAC
        closed[4::2] = touch + preload*JAC/17.
        return opened, closed

    def carrying(self, p0, indices):
        # Test after braking only. Camera checks co-motion, joint deflection
        # distinguishes a loaded finger pair from one closed in free space.
        p, _ = self.poses()
        q = np.asarray(self.obs['q'])
        cmd = np.asarray(self.obs['cmd'])
        load = ((cmd[11::2]-q[11::2])*SIDES).reshape(2, 2)
        return all(np.linalg.norm(p[i]-p0[i]) < .014 and
                   load[i].mean() > .003 for i in indices)

    def at_rest(self, i, name, p, r):
        x, y, l, w, floor, _ = self.order['bins'][name]
        extent = abs(r[i]) @ (.5*self.size)
        return (abs(p[i, 2]-extent[2]-floor) < .001
                and abs(p[i, 0]-x)+extent[0] <= .5*l
                and abs(p[i, 1]-y)+extent[1] <= .5*w)

    def run(self, q):
        arm, hand, pos = q[:7], q[7:], None

        def move(goal, steps, phase, fingers=None, joint=False):
            nonlocal arm, hand, pos
            end = hand if fingers is None else fingers
            if joint:
                q1 = self.robot.ik(goal, ORIENT, arm)
                q0 = arm
            for k in range(1, steps+1):
                s = smooth(k/steps)
                if joint:
                    arm = q0 + s*(q1-q0)
                elif goal is not None:
                    arm = self.robot.ik(pos+s*(goal-pos), ORIENT, arm)
                yield np.concatenate((arm, hand+s*(end-hand))), phase
            hand = end
            if goal is not None:
                pos = goal

        def wait_floor(destinations, phase, minimum):
            # Count time in fresh camera samples. Stability is estimated more
            # tightly than the delivery thresholds, without assuming contact.
            last = None
            stable = 0.
            for k in range(120):
                stamp = self.obs['stamp']
                if last is None or stamp > last[0]:
                    p, r = self.poses()
                    if last is not None:
                        dt = stamp-last[0]
                        ok = all(self.at_rest(i, name, p, r)
                                 and np.linalg.norm(p[i]-last[1][i]) < .008*dt
                                 and np.linalg.norm(r[i]-last[2][i]) < .18*dt
                                 for i, name in destinations)
                        stable = stable+dt if ok else 0.
                    last = stamp, p, r
                    if k >= minimum and stable >= .45:
                        return True
                yield from move(None, 1, phase)
            return False

        start = np.r_[self.center, self.top]+PALM
        both = [0, 1]
        for attempt, preload in enumerate((6.8, 7.8)):
            initial, _ = self.poses()
            opened, closed = self.fingers(preload)
            yield from move(start+.068*UP, 78 if not attempt else 20,
                            'approach', opened, joint=not attempt)
            yield from move(start, 48, 'descend')
            yield from move(None, 9, 'align')
            yield from move(None, 20, 'pinch', closed)
            yield from move(None, 8, 'preload')
            yield from move(start+.045*UP, 37, 'lift')
            yield from move(None, 7, 'verify_lift')
            if self.carrying(initial+.045*UP, both):
                break
            yield from move(start, 44, 'reseat')
            yield from move(None, 20, 'reset_grip', opened)
            yield from move(start+.068*UP, 48, 'backoff')
            p, _ = self.poses()
            if np.any(np.linalg.norm(p-initial, axis=1) > .003):
                return
        else:
            return

        scan = start+.045*UP
        scan[1] += self.order['scan'][1]-self.center[1]
        yield from move(scan, 80, 'scan')
        for _ in range(100):
            if self.obs['events']['registered']:
                break
            yield from move(None, 1, 'read')
        else:
            return
        j = self.colors.index(self.obs['events']['inspect'])
        first = closed.copy()
        first[4+j*4:8+j*4] = opened[4+j*4:8+j*4]

        def target(name, index):
            x, y, _, _, z, _ = self.order['bins'][name]
            return start + [x-self.center[0] + (.017 if index == 0 else -.017),
                            y-self.center[1], z + .016 - self.bottom]

        test = target('test', j)
        release = target('release', 1-j)
        yield from move(test+.064*UP, 98, 'to_test')
        yield from move(test, 60, 'lower_test')
        yield from move(None, 12, 'brake_test')
        if not self.carrying(initial+test-start, both):
            return
        yield from move(None, 13, 'open_test', first)
        placed = [(j, 'test')]
        if not (yield from wait_floor(placed, 'wait_test', 50)):
            return
        if not self.carrying(initial+test-start, [1-j]):
            return

        yield from move(test+.085*UP, 50, 'clear_test')
        yield from move(release+.085*UP, 105, 'to_release')
        yield from move(release, 58, 'lower_release')
        yield from move(None, 12, 'brake_release')
        if not self.carrying(initial+release-start, [1-j]):
            return
        yield from move(None, 13, 'open_release', opened)
        yield from move(None, 22, 'settle')
        yield from move(release+.127*UP, 60, 'withdraw')
        placed.append((1-j, 'release'))
        if not (yield from wait_floor(placed, 'verify_both', 28)):
            return
        while True:
            yield from move(None, 1, 'done')

    def step(self, o):
        self.obs = o
        if self.program is None:
            if o['geometry'] is None or not self.acquire(o):
                return o['cmd'], 'observe' if o['t'] < 2 else 'stop'
            self.program = self.run(np.array(o['cmd']))
        return next(self.program, (o['cmd'], 'stop'))
