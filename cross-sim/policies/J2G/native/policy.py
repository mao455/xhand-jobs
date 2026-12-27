"""J2 | three finger pick and place | v2

Survey -> empty approach -> align -> pinch -> lift -> check -> carry ->
check -> lower -> open -> withdraw -> verify. A confirmed miss consumes
one source candidate; the receiving slot stays unchanged.
"""
import numpy as np
from robot import Robot, rx, DOWN

# Plane fit from the public hand meshes. The origin is between three supports.
FRAME = rx(-.15) @ DOWN
OFFSET = np.array([.006, .08627254, -.10453344])
CONTACT = np.array([1.66002, .1, 1.48726, 0., .55, .54, 1.08412, .75588,
                    1.0272, .8128, .5, .6])
PER_N = np.array([.000253, .003745, .001112, 0., 0., 0., .002433, .00167,
                  .0024, .00167, 0., 0.])
OPEN = CONTACT - 32 * PER_N
PRESS = CONTACT + 6 * PER_N
Z = .054
HIGH = .159


def grid(red):
    return np.array([red + [.061 * (i % 4 - 1.5), .126 * (i // 4 - .5)]
                     for i in range(8)])


def locate(clouds, parts, anchor):
    """Use vertical shaft faces only. The grid is also a prior for missing views."""
    results = {}
    for key in parts:
        p = clouds.get(key)
        if p is None or len(p) < 8:
            continue
        p = p[(p[:, 2] > .012) & (p[:, 2] < .068), :2]
        if len(p) < 8:
            continue
        median = np.median(p, axis=0)
        i = np.argmin(np.linalg.norm(anchor - median, axis=1))
        u = (p - anchor[i]) * 1000.
        u = u[(abs(u[:, 0]) < 28) & (abs(u[:, 1]) < 23)]
        if len(u) < 8:
            continue
        offset = []
        for j, w in enumerate([21, 16]):
            a = u[abs(u[:, 1-j]) < (11 if j == 0 else 15), j]
            samples = []
            for sign in [-1, 1]:
                edge = a[abs(a - sign * w) < 6.5]
                if len(edge) >= 5:
                    samples.append(np.median(edge) - sign * w)
            offset.append(np.mean(samples) if samples else 0.)
        results[i] = (key, anchor[i] + .001 * np.clip(offset, -4.5, 4.5))
    return results


class Policy:
    def __init__(self):
        self.robot = Robot()
        self.plan = self.run()

    def step(self, o):
        self.obs = o
        return next(self.plan)

    def line(self, phase, steps, xyz=None, hand=None, first=False):
        initial = self.cmd.copy()
        if xyz is not None:
            if first:
                target = self.robot.ik(xyz - OFFSET, FRAME, initial)
            else:
                origin = self.xyz
        for k in range(1, steps + 1):
            t = k / steps
            u = t*t*(3 - 2*t)
            q = self.cmd.copy()
            if xyz is not None:
                if first:
                    q[:7] = initial[:7] + u * (target - initial[:7])
                else:
                    p = origin + u * (xyz - origin)
                    q[:7] = self.robot.ik(p - OFFSET, FRAME, self.cmd)
            if hand is not None:
                q[7:] = initial[7:] + u * (hand - initial[7:])
            self.cmd = q
            yield q, phase
        if xyz is not None:
            self.xyz = xyz

    def sight(self, key):
        """A delayed view is useful at stationary checkpoints. Metres, or None."""
        p = self.obs.get('clouds', {}).get(key)
        if p is None or len(p) < 32:
            return None
        return np.median(p[::max(1, len(p)//400)], axis=0)

    def loaded(self, key, center):
        # A raised shaft or two opposing fingers deflected against the command.
        p = self.sight(key)
        if p is not None and p[2] > .100 and np.linalg.norm(p[:2] - center) < .050:
            return True
        residual = PRESS - self.obs['q'][7:]
        return residual[1] > .003 and residual[6] + residual[8] > .003

    def transfer(self, prefix, pickup, key, dest):
        start = np.r_[pickup, HIGH]
        finish = np.r_[dest, HIGH]
        first = self.xyz is None
        n = 48 if first else max(41, int(np.linalg.norm(start - self.xyz)*175))
        yield from self.line(prefix+'approach', n, start, OPEN, first)
        yield from self.line(prefix+'descend', 34, np.r_[pickup, Z])
        yield from self.line(prefix+'settle', 8)
        yield from self.line(prefix+'close', 19, hand=PRESS)
        yield from self.line(prefix+'press', 7)
        yield from self.line(prefix+'lift', 37, start)
        yield from self.line(prefix+'check', 6)
        if not self.loaded(key, pickup):
            yield from self.line(prefix+'empty', 16, hand=OPEN)
            return False

        n = max(52, int(np.linalg.norm(finish - start)*255))
        yield from self.line(prefix+'carry', n, finish)
        yield from self.line(prefix+'arrive', 5)
        if not self.loaded(key, dest):
            # If fingers unloaded early, keep clear of a potentially occupied site.
            yield from self.line(prefix+'lost', 16, hand=OPEN)
        else:
            yield from self.line(prefix+'lower', 37, np.r_[dest, Z+.005])
            yield from self.line(prefix+'rest', 7)
            yield from self.line(prefix+'release', 15, hand=OPEN)
            yield from self.line(prefix+'withdraw', 26, finish)

        yield from self.line(prefix+'observe', 6)
        # Do not double-fill after an occlusion. Retry only with positive evidence.
        p = self.sight(key)
        if p is not None and p[2] < .094:
            if np.linalg.norm(p[:2] - dest) < .045:
                yield self.cmd, prefix+'verified'
                return True
            if np.linalg.norm(p[:2] - pickup) < .045:
                yield self.cmd, prefix+'returned'
                return False
        yield self.cmd, prefix+'uncertain'
        return True

    def run(self):
        order = self.obs['order']
        st = np.array(order['stations'])
        anchor = grid(st[0])
        self.cmd = np.array(self.obs['q'], dtype=float)
        self.xyz = None
        yield from self.line('survey', 10)
        known = locate(self.obs.get('clouds', {}), order['parts'], anchor)
        # Disjoint queues keep substitutes free for both cups. Consume at most
        # four once-only sources per side, preferring the nearer (+y) row.
        for cup, queue in [(1, [4, 5, 1, 0]), (2, [7, 6, 2, 3])]:
            count = order['counts'][cup]
            for slot in range(count):
                x = (slot - .5*(count-1)) * .068 * (1 if cup == 1 else -1)
                dest = st[cup] + [x, 0.]
                while queue and self.obs['t'] < 110:
                    i = queue.pop(0)
                    key, pickup = known.get(i, (None, anchor[i]))
                    placed = yield from self.transfer(f'{i}>{cup}.{slot}/', pickup, key, dest)
                    if placed:
                        break
        while True:
            yield self.cmd, 'done'
