"""J2. Visual inventory -> select -> pinch -> lift check -> carry -> release
-> withdraw -> audit. A confirmed miss returns to selection with a new part.
All poses and grasps are derived from the order and current observations.
"""
import numpy as np
from robot import Robot, rz
from geometry import planes
from j2_vision import inventory, estimate, SIZES

VERSION = 'P6.1'
PICK_Z = .058
FLIGHT_Z = .166
# Geometric drop clearance and maximum extra allowance for vertical creep.
DROP = .004
MAX_COMP = .014
LOAD = 5.
RATE = np.array([3.]*7+[5.]*12)/60


def ease(u):
    return u**3*(10+u*(-15+6*u))


def at(xy, z):
    return np.array([xy[0], xy[1], z])


class Policy:
    def __init__(self):
        self.robot = Robot()
        self.grips = {}
        for width in SIZES[:, 1]:
            self.grips[width] = planes(self.robot, width*.001, pitch=-.05, distal=1.76, spacing=.006)
        self.run = self.work()
        self.last = None
        self.cuts = 0
        self.audit = []
        self.releases = []
        self.squeeze = []
        self.phase = 'init'
        self.limited = 0

    def step(self, o):
        self.o = o
        active = np.asarray(o['cmd'], dtype=float)
        if self.last is None:
            self.last = active.copy()
        try:
            target, phase = next(self.run)
        except StopIteration:
            # Freeze the applied command even if the last packet was clipped.
            return active.copy(), 'done'
        # The transmitted reference can lag after an interrupted close.
        if np.any(np.abs(target-active) > RATE):
            target = np.clip(target, active-RATE, active+RATE)
            self.limited += 1
        self.last = target.copy()
        self.phase = phase
        return target, phase

    def hold(self, n, label):
        for _ in range(n):
            yield self.last.copy(), label

    def move(self, n, label, xyz=None, fingers=None, joints=None, wait=0):
        """Cartesian interpolation during work. Joint interpolation in free space."""
        q0 = self.last.copy()
        arm = q0[:7]
        if xyz is not None:
            x0 = self.robot.fk(arm)[0] + self.offset
        hand = q0[7:]
        for t in range(1, n+1):
            f = ease(t/n)
            if xyz is not None:
                arm = self.robot.ik(x0 + f*(xyz-x0) - self.offset, self.R, arm)
            elif joints is not None:
                arm = q0[:7] + f*(joints-q0[:7])
            if fingers is not None:
                hand = q0[7:] + f*(fingers-q0[7:])
            q = np.concatenate((arm, hand))
            scale = np.max(np.abs(q-self.last)/RATE)
            if scale > 1:
                self.cuts += 1
                a = self.last
                for j in range(1, int(np.ceil(scale))):
                    yield a + (q-a)*j/np.ceil(scale), label
            yield q, label
        yield from self.hold(wait, label)

    def evidence(self, item, dest):
        """Location of the bulk of one label, with disjoint red/goal gates."""
        p = self.o['clouds'][item.color]
        if len(p) < 20:
            return 'hidden'
        mid = np.median(p, axis=0)
        if np.linalg.norm(mid[:2]-dest) < .045 and mid[2] < .093:
            return 'placed'
        if np.linalg.norm(mid[:2]-item.xy) < .038 and mid[2] < .09:
            return 'stock'
        if mid[2] > .095:
            return 'high'
        return 'other'

    def loaded(self, closed):
        # Settled actuator deflection at the thumb and opposing finger bases.
        e = closed - np.asarray(self.o['q'])[7:]
        return .001 < e[1] < .035 and .0015 < e[6]+e[8] < .055

    def balance(self, touch, dq, load):
        """Infer opposition from settled joint deflection, without a force sensor.

        Project onto the nominal closure direction in the servo stiffness
        metric. On normal parts leave the original trajectory unchanged.
        Bias both grip and unloading references if skin contact is early or
        late. Keep the earlier pre-grasp for the final opening.
        """
        weights = dq * self.robot.m.actuator_gainprm[7:, 0]
        projection = weights / (weights @ dq)
        bias = 0.
        for attempt in range(3):
            err = self.last[7:] - np.asarray(self.o['q'])[7:]
            response = float(err @ projection)
            self.squeeze.append((response, bias))
            # Nominal pinch gives ~3.5, open fingers held back give >30.
            if 2.6 <= response <= 4.6 or response > 11. or attempt == 2:
                break
            new_bias = float(np.clip(bias + 1.2*(3.5-response), -5., 6.))
            if abs(new_bias-bias) < .1:
                break
            bias = new_bias
            yield from self.move(6, 'adjust', fingers=touch+dq*(load+bias), wait=4)
        return touch+dq*bias, touch+dq*(load+bias)

    def clearance(self, item, dest):
        """Estimate vertical slip just before lowering, in the delayed stereo pair.

        The lower silhouette is visible from the side. At this waypoint the
        commanded nominal bottom is table + floor + lift. A low quantile
        avoids isolated stray returns. Allow for a little more creep during
        descent, and bound the response to a bad frame.
        """
        pts = self.o['clouds'][item.color]
        if len(pts):
            pts = pts[np.max(np.abs(pts[:, :2]-dest), axis=1) < .050]
        if len(pts) < 160 or np.median(pts[:, 2]) < .10:
            return .008
        nominal = .005 + FLIGHT_Z - PICK_Z
        # 1st percentile lies about 0.5 mm above the bottom at this range.
        slip = nominal - float(np.quantile(pts[:, 2], .01)) + .0005
        return DROP + float(np.clip(1.25*(slip-.0006), 0., MAX_COMP))

    def transfer(self, item, dest, retry):
        R, offset, pre, touch, dq = self.grips[self.size[1]]
        load_ref = LOAD + .6*retry
        closed = touch + dq*load_ref
        turn = rz(item.yaw)
        self.R, self.offset = turn@R, turn@offset
        top = at(item.xy, FLIGHT_Z)
        start = self.robot.ik(top-self.offset, self.R, self.last[:7])
        # A quintic peaks at 1.875 times the average joint rate.
        duration = max(28, int(np.ceil(43*np.max(np.abs(start-self.last[:7])))),
                       int(np.ceil(25*np.max(np.abs(pre-self.last[7:])))))
        yield from self.move(duration, 'align', joints=start, fingers=pre, wait=3)
        yield from self.move(25, 'descend', xyz=at(item.xy, PICK_Z), wait=6)
        yield from self.move(9, 'contact', fingers=touch)
        yield from self.move(7, 'pinch', fingers=closed, wait=3)
        touch, closed = yield from self.balance(touch, dq, load_ref)
        yield from self.move(28, 'lift', xyz=top, wait=3)
        sight = self.evidence(item, dest)
        load = self.loaded(closed)
        self.audit.append((item.color, 'lift', sight, bool(load)))
        if not load and sight == 'hidden':
            # The fingers are clear of the tray. Wait for a fresh pair
            # before moving laterally if both load signals are absent.
            yield from self.hold(6, 'inspect')
            sight = self.evidence(item, dest)
            load = self.loaded(closed)
        if sight == 'stock' and not load:
            yield from self.move(14, 'miss', fingers=pre)
            return 'stock'
        length = np.linalg.norm(item.xy-dest)
        yield from self.move(max(36, int(np.ceil(175*length))), 'carry',
                             xyz=at(dest, FLIGHT_Z), wait=4)
        if not self.loaded(closed) and self.evidence(item, dest) == 'stock':
            yield from self.move(14, 'miss', fingers=pre)
            return 'stock'
        gap = self.clearance(item, dest)
        self.releases.append((item.color, gap))
        yield from self.move(28, 'lower', xyz=at(dest, PICK_Z+gap), wait=6)
        yield from self.move(6, 'unload', fingers=touch)
        yield from self.move(9, 'release', fingers=pre, wait=2)
        last = self.index + 1 == self.required
        yield from self.move(26 if last else 23, 'withdraw',
                             xyz=at(dest, FLIGHT_Z+(.015 if last else 0)), wait=5)
        return self.evidence(item, dest)

    def verify(self, item, dest, outcome):
        if outcome in ('placed', 'stock'):
            return outcome
        # A temporarily occluded label does not warrant dispensing another part.
        for _ in range(3):
            yield from self.hold(4, 'inspect')
            outcome = self.evidence(item, dest)
            if outcome in ('placed', 'stock'):
                return outcome
        yield from self.move(24, 'inspect', xyz=at(dest, FLIGHT_Z+.065), wait=9)
        return self.evidence(item, dest)

    def work(self):
        o = self.o['order']
        stations = np.array(o['stations'])
        self.stock = {}
        for attempt in range(10):
            yield from self.hold(6 if not attempt else 4, 'survey')
            self.stock, self.size = inventory(o, self.o['clouds'])
            if len(self.stock) == 8:
                break
        if len(self.stock) < sum(o['counts'][1:]):
            yield from self.hold(1, 'stop')
            return
        jobs = []
        for cup in (1, 2):
            n = o['counts'][cup]
            xs = {1: [0.], 2: [-.039, .039], 3: [-.065, 0., .065]}[n]
            if cup == 2:
                xs = xs[::-1]
            for x in xs:
                jobs.append((cup, stations[cup]+[x, .006]))
        self.required = len(jobs)
        failed = set()
        self.index = 0
        while self.index < len(jobs) and self.o['t'] < o['limit']-12:
            cup, dest = jobs[self.index]
            if not self.stock:
                break
            # Use the +y row first. Its removal clears the corridor for the
            # fifth delivery. Avoid a failed slot while alternatives remain.
            def cost(slot):
                part = self.stock[slot]
                return ((slot in failed), (slot < 4), np.linalg.norm(part.xy-dest))
            slot = min(self.stock, key=cost)
            item = self.stock.pop(slot)
            if self.index or failed:
                revised = estimate(item.color, self.o['clouds'][item.color], stations[0], self.size)
                if revised and revised.slot == slot and revised.support >= 35:
                    item = revised
            outcome = yield from self.transfer(item, dest, slot in failed)
            outcome = yield from self.verify(item, dest, outcome)
            self.audit.append((item.color, cup, outcome))
            if outcome == 'stock':
                if slot not in failed:
                    self.stock[slot] = item
                    failed.add(slot)
            elif outcome == 'placed':
                self.index += 1
            else:
                yield from self.hold(1, 'stop')
                return
        if self.index != len(jobs):
            yield from self.hold(1, 'stop')
