"""Closed-loop source-to-tray controller for the simulated A station."""
import numpy as np

from grasp import vertical, grip, along, travel, blend, ref
from planner import scan
from slide import slide
from vision import axes, Box

HIGH = .138
COLORS = ('red', 'blue')
SLOTS = np.array([[-.035, .031], [.035, .031], [-.035, -.031], [.035, -.031]])
# Thumb yaw correction (rad), commanded press and trailing offset (mm).
PUSH_STYLES = [(0, 2, 6), (1.5, 2.1, 6), (-1.4, 2.5, 7),
               (2.9, 1.8, 6), (.6, 3, 7), (-.6, 2, 3)]


def holding(q, cl):
    """Test for sustained opposing finger deflections at a stationary pose."""
    err = cl - q[7:]
    return err[1] > .002 and err[6]+err[8] > .0015


def point_distance(p, x):
    return np.linalg.norm(p-x)


class Policy:
    streams = ('clouds',)

    def __init__(self):
        self.sent = {c: 0 for c in COLORS}
        self.failed = []
        self.pushed = []
        self.moves = self.run()
        self.cmd = ref().home()
        self.first = False

    def step(self, o):
        self.obs = o
        self.first = bool(o['events'].get('first', False))
        self.cmd, phase = next(self.moves)
        return self.cmd.copy(), phase

    def do(self, path, name):
        for q in path:
            yield q, name

    def wait(self, ticks, name):
        for _ in range(ticks):
            yield self.cmd, name

    def pick(self, g, path, dest):
        color = g.b.color
        _, pre, contact, dq, _ = grip(g.w/1000)
        cl = contact + 4*dq
        above = np.r_[path[0], pre]
        yield from self.do(travel(self.cmd, above, 68), 'approach_'+color)
        yield from self.wait(9, 'align')

        # Slow down near contact. Retract along the executed prefix if a
        # finger is unexpectedly displaced before the closing command.
        down = np.vstack([along(path[:6], pre, 32), along(path[5:], pre, 40)])
        for i, q in enumerate(down):
            yield q, 'descend'
            if max(abs(self.obs['q'][7:]-pre)) > .017:
                yield from self.do(down[:i+1][::-1], 'blocked')
                self.failed.append(g)
                return
        yield from self.wait(10, 'settle')
        closed = np.r_[path[-1], cl]
        yield from self.do(blend(self.cmd, closed, 16), 'grasp')
        yield from self.wait(10, 'preload')
        yield from self.do(along(path[::-1], cl, 52), 'lift')
        yield from self.wait(10, 'weigh')
        if not holding(self.obs['q'], cl):
            self.failed.append(g)
            yield from self.do(blend(self.cmd, above, 15), 'miss')
            return

        yield from self.do(travel(self.cmd, np.r_[dest[0], cl], 88), 'carry_'+color)
        yield from self.do(along(dest, cl, 36), 'lower')
        yield from self.wait(12, 'settle')
        if holding(self.obs['q'], cl):
            self.sent[color] += 1
        yield from self.do(blend(self.cmd, np.r_[dest[-1], pre], 13), 'release_'+color)
        yield from self.wait(8, 'clear')
        yield from self.do(along(dest[::-1], pre, 32), 'retreat')
        self.failed.clear()

    def choose_slide(self, boxes, points, need):
        """Rank pushes by distance from walls and stock after the move."""
        bins = self.order['bins']['source']
        mid = np.array(bins[:2])*1000
        limit = np.array(bins[2:4])*500
        choices = []
        for b in boxes:
            if b.qual < .86:
                continue
            if np.any((np.linalg.norm(points[:, :2]-b.xy, axis=1) < 19) & (points[:, 2] > b.top+3)):
                continue
            others = [c.xy for c in boxes if point_distance(c.xy, b.xy) > 23 and c.qual > .75]
            retries = sum(point_distance(p, b.xy) < 15 for p in self.pushed[-4:])
            for a in np.arange(16)*(np.pi/8):
                vec = axes(a)[:, 0]
                goal = b.xy + vec*32
                margin = min(limit - abs(goal-mid))
                if margin < 27:
                    continue
                measure = min([point_distance(goal, c) for c in others]+[90])
                score = min(margin-16, 48) + min(measure-32, 42)*1.3 + min(b.qual, 1.45)*9
                score += 20*(b.color in need) - 22*retries
                choices.append((score, b, vec, a, False))

        # An object resting on an edge has no horizontal patch. If a high
        # ridge remains, nudge the ridge into the bin and refit after settling.
        for c in need:
            p = self.obs['clouds'][c]*1000.
            p = p[(abs(p[:, :2]-mid) < limit+2).all(1)]
            if len(p) < 45:
                continue
            top = np.quantile(p[:, 2], .998)
            if top < 39:
                continue
            peak = p[p[:, 2] > top-3, :2]
            if len(peak) < 6:
                continue
            xy = peak.mean(0)
            if np.linalg.norm(peak.std(0)) > 19:
                continue
            if any(point_distance(b.xy, xy) < 22 and abs(b.top-top) < 3 and b.qual > .86 for b in boxes):
                continue
            if min(limit-abs(xy-mid)) < 14:
                continue
            a = np.arctan2(*(mid-xy)[::-1]) % (2*np.pi)
            proxy = Box(c, xy, 0, 0, 0, 6, top, 0.)
            choices.append((95., proxy, axes(a)[:, 0], a, True))

        for _, b, vec, a, tip in sorted(choices, key=lambda x: -x[0]):
            # Change the thumb compliance axis on repeated slip.
            n = sum(point_distance(p, b.xy) < 16 for p in self.pushed)
            turn, depth, offset = PUSH_STYLES[n % len(PUSH_STYLES)]
            if tip:
                depth, offset = 3, 4
            yaw = (a+turn) % (2*np.pi) - np.pi
            offset = min(offset, max(0, min(limit-abs(b.xy-mid))-14))
            try:
                steps = slide(b.xy*.001, vec, b.top*.001, .001*depth, .001*offset, yaw, .039)
                return steps, b
            except ValueError:
                continue

    def select(self, plans, need):
        for g in plans:
            b = g.b
            if b.color not in need or g.wall < 1.5 or g.gap < -.5:
                continue
            if any(point_distance(h.b.xy, b.xy) < 10 and abs(h.yaw-g.yaw) < .4
                   for h in self.failed[-6:]):
                continue
            dxy = self.order['bins'][b.color][:2] + SLOTS[self.sent[b.color]]
            try:
                path = vertical(*(b.xy*.001), HIGH, g.z*.001, g.yaw)
                dest = vertical(*dxy, HIGH, .051, -.22 if b.color == 'blue' else .08)
                return g, path, dest
            except ValueError:
                continue

    def run(self):
        # Advance only one request per callback. Expensive scans happen
        # while stationary, so a skipped decision holds a resting pose.
        self.order = self.obs['order']
        self.cmd = np.array(self.obs['cmd'])
        yield from self.wait(8, 'start')
        while True:
            quotas = [4, 4] if self.first else self.order['first']
            need = [c for c, n in zip(COLORS, quotas) if self.sent[c] < n]
            if not need:
                yield from self.wait(48, 'confirm')
                if all(n >= 4 for n in self.sent.values()) and self.first:
                    while True:
                        yield self.cmd, 'done'
                continue

            plans, points, boxes = scan(self.order, self.obs['clouds'])
            choice = self.select(plans, need)
            if choice:
                self.action = choice[0]
                yield from self.pick(*choice)
            else:
                sol = self.choose_slide(boxes, points, need)
                if sol:
                    steps, b = sol
                    self.action = b
                    self.pushed.append(b.xy)
                    yield from self.do(travel(self.cmd, steps[0], 68), 'approach_push')
                    for s, name in zip(steps[1:], ('touch', 'press', 'slide', 'up')):
                        yield from self.do(s, name)
                else:
                    yield from self.wait(60, 'look')
            yield from self.wait(15, 'observe')
