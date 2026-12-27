"""Visual, two-stage bin picking. Each Policy instance handles one order."""
from collections import deque
import numpy as np

from movement import Arm, PathPlan, Tool, drag, library
from picking import Picker
from vision import Scanner


class Policy:
    streams = ('rgb', 'ideal', 'mask')
    colors = ('red', 'blue')

    def __init__(self):
        self.arm = Arm()
        self.lib = library()
        self.scanner = None
        self.seq = deque()
        self.pending = None
        self.slots = {}  # observed mask ID -> (receiving bin, reserved quadrant)
        self.attempts = []
        self.finished = False
        self.waiting = None
        self.recheck = False
        self.last_phase = None

    def observe(self, o):
        if self.scanner is None:
            self.scanner = Scanner(o)
            self.bins = o['order']['bins']
            self.pick = Picker(self.lib, self.bins)
        return self.scanner.scan(o)

    def survey(self, q):
        """Restore an unobstructed viewpoint and wait out the camera latency."""
        path = PathPlan(self.arm, q)
        path.joint('overview', .95, self.arm.home())
        path.hold('survey', 18)
        self.seq.extend(path.seq)
        self.recheck = True

    def verify(self, q, blocks):
        if not self.pending:
            return
        target, grip, k = self.pending
        actual = next((b for b in blocks if b.key == target.key), None)
        box = self.bins[target.color]
        if actual is None and not self.recheck:
            self.survey(q)
            return
        if (actual is not None and actual.color == target.color
                and np.all(abs(actual.p[:2] - box[:2]) < np.array(box[2:4]) / 2)):
            self.slots[target.key] = (target.color, k)
        else:
            self.pick.fail.append((target.key, target.p, grip.yaw))
        self.pending = None
        self.recheck = False

    def transport(self, q, target, grip, p):
        k = next(i for i in range(4) if (target.color, i) not in self.slots.values())
        goal = np.r_[self.bins[target.color][:2], .065]
        goal[:2] += [.036 * (2*(k % 2)-1), .033 * (1-2*(k // 2))]
        path = PathPlan(self.arm, q)
        path.pick(grip, p)
        path.place(grip, goal)
        self.pending = (target, grip, k)
        self.seq.extend(path.seq)

    def decide(self, o, q):
        blocks = self.observe(o)
        self.verify(q, blocks)
        if self.seq:
            return
        src = [b for b in blocks if b.p[1] < .015]
        delivered = {c: sum(a == c for a, _ in self.slots.values()) for c in self.colors}
        first = o['events']['first']
        print(round(o['t'], 2), o['events'], delivered, 'source',
              [(b.key, b.color, (b.p*1000).round().astype(int).tolist(), round(b.R[2, 2], 4))
               for b in src], flush=True)
        quota = [4, 4] if first else o['order']['first']
        needs = {c: n-delivered[c] for c, n in zip(self.colors, quota)}
        if max(needs.values()) <= 0:
            if first:
                self.finished = True
                return
            # Stock may take a while to settle. Never start the second lot on a timer.
            if self.waiting is None:
                self.waiting = o['t']
            if o['t'] - self.waiting > 1.5 and not self.recheck:
                self.survey(q)
            else:
                self.seq.extend([(q, 'confirm')]*6)
            return

        choice = self.pick.best(src, needs)
        if choice is not None:
            self.recheck = False
            self.transport(q, *choice)
            return
        shift = self.pick.separate(src, needs, self.attempts)
        if shift is None:
            self.survey(q)
            return
        self.recheck = False
        p, delta, angle = shift
        path = PathPlan(self.arm, q)
        drag(path, Tool(angle), p, delta, depth=.00135)
        path.hold('survey', 9)
        self.seq.extend(path.seq)

    def step(self, o):
        q = np.array(o['cmd'])
        if self.last_phase == 'lift' and self.seq and self.seq[0][1] == 'carry':
            # The thumb servo deflects about 9 mrad when the block is in the pinch.
            # With no preload, look again before traversing the bin boundary.
            if abs(q[8] - o['q'][8]) < .002:
                self.seq.clear()
                self.survey(q)
        if not self.seq and not self.finished:
            if o['stamp'] < 0:
                return q, 'look'
            self.decide(o, q)
        if self.finished:
            return q, 'done'
        cmd, self.last_phase = self.seq.popleft()
        return cmd, self.last_phase
