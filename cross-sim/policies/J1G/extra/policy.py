"""J1. All measurements in metres and radians. One generator per order.

Observe -> approach -> pinch -> lift/check -> read -> inspect -> insert ->
unload -> withdraw/verify. Empty grasp: back out and measure again.
No scan: change reader height, then replace and try another grasp.
If the book needs repositioning after a scan, stay over the rack.
Only the first measured rack reference survives between orders in a chain.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from archive_pose import Book, measure, hand_pose
from robot import Robot, rz
from geometry import planes


def ramp(i, n):
    u = i / n
    return u**3 * (10 + u*(6*u - 15))


class Policy:
    chain_memory = True
    grip = .120               # height above the bottom at first contact
    lift = .112               # neighbours at most .084 high
    force = 6.8               # preload in geometry.planes units, not a force reading
    drop = .0009              # nominal release clearance
    rates = np.array([.046]*7 + [.078]*12)

    def __init__(self):
        self.r = Robot()
        self.cycle = self.origin = None

    def step(self, o):
        self.obs = o
        if self.cycle != o['cycle'] or o['t'] == 0:
            self.cycle = o['cycle']
            if self.cycle == 1:
                self.origin = None
            self.cmd = np.asarray(o['cmd'], float).copy()
            self.plan = self.run(o['order'])
        phase = next(self.plan, 'done')
        # The interface echoes the active target. Respect it even after a lost
        # update instead of assuming that the entire previous motion executed.
        active = np.asarray(o['cmd'])
        return active + np.clip(self.cmd-active, -self.rates, self.rates), phase

    def hold(self, name, n):
        for _ in range(n):
            yield name

    def move(self, name, n, point=None, axes=None, hand=None):
        """Interpolate in the pinch frame. Continue IK on the same arm branch."""
        start, rot, fingers = self.point, self.axes, self.cmd[7:]
        if axes is not None:
            delta = Rotation.from_matrix(axes @ rot.T).as_rotvec()
        for i in range(1, n+1):
            f = ramp(i, n)
            if point is not None:
                self.point = start + f*(point-start)
            if axes is not None:
                self.axes = Rotation.from_rotvec(f*delta).as_matrix() @ rot
            arm = self.solve() if axes is not None or point is not None else self.cmd[:7]
            h = fingers if hand is None else fingers + f*(hand-fingers)
            goal = np.concatenate((arm, h))
            # Keep the planned endpoint even when a turn needs extra control ticks.
            before = self.cmd
            count = max(1, int(np.ceil(np.max(abs(goal-before)/self.rates))))
            for j in range(1, count+1):
                self.cmd = goal if j == count else before+(goal-before)*(j/count)
                yield name

    def solve(self):
        return self.r.ik(self.point - self.axes @ self.offset,
                         self.axes @ self.palm, self.cmd)

    def observe(self, rack, phase, timeout):
        """Use distinct exposures only. Ignore missing or ill-conditioned fits."""
        seen = -1.
        fits = []
        for _ in range(timeout):
            if self.obs['stamp'] > seen:
                seen = self.obs['stamp']
                b = measure(self.obs['target'], rack)
                if b is not None:
                    fits.append(b)
                    if len(fits) == 3:
                        break
            yield phase
        if fits:
            return Book(*(np.median(f, axis=0) for f in zip(*fits)))
        return None

    def approach(self, preload):
        b = self.book
        # Align the heights of opposing pad supports across the thickness range.
        pitch = np.clip(-.05 - 8.5*(b.width-.034), -.115, -.045)
        # A lower spine on the short/long family moves the mass towards -x.
        spine = b.length < .072 or b.length > .086
        self.palm, self.offset, self.pre, self.contact, dq = planes(
            self.r, b.width, spacing=.008, pitch=pitch,
            center_x=.00565 + .00095*spine)
        self.closed = self.contact + preload*dq
        self.point = np.r_[b.xy, self.grip + .105]
        self.axes = rz(b.yaw)
        start = self.cmd
        goal = np.r_[self.solve(), self.pre]
        n = max(16, int(np.ceil(1.9*np.max(abs(goal-start) /
                            np.array([.031]*7 + [.056]*12)))))
        for i in range(1, n+1):
            self.cmd = start + ramp(i, n)*(goal-start)
            yield 'approach'
        yield from self.move('lower', 32, np.r_[b.xy, self.grip])
        yield from self.hold('settle', 7)
        yield from self.move('pinch', 22, hand=self.closed)
        yield from self.hold('grip', 7)

    def opposed(self):
        active = np.asarray(self.obs['cmd'])
        err = active - self.obs['q']
        return (np.max(abs(active[7:]-self.closed)) < .006 and
                .002 < err[8] < .055 and .003 < err[13]+err[15] < .075)

    def lifted(self):
        # Near the end of the lift, both cameras see the lower part of the book.
        # A confidently low target and unloaded fingers indicate an empty hand.
        pc = self.obs['target']
        if len(pc) > 150:
            high = np.quantile(pc[:, 2], .96)
            if high > .19:
                return True
            if high < .17 and not self.opposed():
                return False
        return self.opposed()

    def held(self, xy, rise):
        expected = np.r_[xy, self.book.height/2 + rise]
        return hand_pose(self.obs['target'], self.book, expected)

    def read(self, station):
        full = np.r_[station, self.grip + self.lift]
        yield from self.move('transfer', 62, full, np.eye(3))
        for _ in range(38):
            if self.obs['events']['scanned']:
                break
            yield 'scan'
        if not self.lifted():
            return False
        pose = self.held(station, self.lift)
        if not self.obs['events']['scanned']:
            # Re-aim using the measured cover normal. Lowering at the station
            # changes the three sight lines without crossing the rack at low z.
            lower = full - [0., 0., .026]
            rotation = np.eye(3)
            if pose is not None:
                center, axes = pose
                rotation = axes.T
                target = np.r_[station, self.book.height/2 + self.lift - .026]
                correction = target + rotation @ (full-center) - lower
                lower += np.clip(correction, -.012, .012)
            yield from self.move('resight', 28, lower, rotation)
            for _ in range(44):
                if self.obs['events']['scanned']:
                    break
                yield 'rescan'
            yield from self.move('raise', 28, full, np.eye(3))
            yield from self.hold('check', 9)
            if not self.lifted():
                return False
            pose = self.held(station, self.lift)
        self.station_pose = pose
        # Allow extra clearance on the return leg if the book has slipped.
        if pose is not None:
            sag = self.lift + self.book.height/2 - pose[0][2]
            if sag > .004:
                self.extra = min(.016, 1.25*sag)
                yield from self.move('raise', 18, full+[0., 0., self.extra])
        return True

    def inspect(self):
        """Estimate payload transform after arm settling and camera delay."""
        poses = []
        seen = -1.
        for i in range(15):
            if i >= 10 and self.obs['stamp'] > seen:
                seen = self.obs['stamp']
                pose = self.held(self.origin, self.lift+self.extra)
                if pose is not None:
                    poses.append(pose)
            yield 'inspect'
        if poses:
            centers, axes = zip(*poses)
            return np.median(centers, axis=0), Rotation.from_matrix(np.array(axes)).mean().as_matrix()
        return None

    def replace(self, station, local):
        hover = np.r_[self.origin, self.grip + self.lift + self.extra]
        yield from self.move('return', 24 if local else 62, hover, np.eye(3))
        pose = yield from self.inspect()
        if not self.lifted():
            return False
        if pose is None and self.station_pose is not None:
            center, axes = self.station_pose
            pose = center + np.r_[self.origin-station, self.extra], axes
        if pose is not None:
            center, axes = pose
            # Invert the measured book transform about its centre. The small
            # horizontal bias compensates for lateral motion as the pads unload.
            expected = np.r_[self.origin, self.book.height/2+self.lift+self.extra]
            corrected = expected + axes.T @ (hover-center)
            shift = np.clip(corrected-hover, [-.006, -.006, 0], [.006, .006, .024])
            # Extrapolate creep for the remaining lowering time, discounting
            # the initial elastic deflection. Limit any extra free fall.
            shift[2] += np.clip(.30*(shift[2]-.0014), 0., .004)
            shift[:2] += [.00025, -.0007]
            yield from self.move('align', 17, hover+shift, axes.T)
        end = self.point - [0., 0., self.lift+self.extra-self.drop]
        yield from self.move('insert', 44, end)
        yield from self.hold('land', 8)
        yield from self.move('unload', 12, hand=self.contact)
        yield from self.move('open', 16, hand=self.pre)
        yield from self.move('withdraw', 30, self.point+[0., 0., .105])
        return True

    def run(self, order):
        rack, station = map(np.asarray, (order['rack'], order['station']))
        for attempt in range(3):
            if self.obs['t'] > 29.:
                return
            self.book = yield from self.observe(rack, 'perceive', 36)
            if self.book is None:
                return
            if self.origin is None:
                self.origin = self.book.xy.copy()
            self.extra = 0.
            self.station_pose = None
            yield from self.approach(self.force + .6*attempt)
            if self.opposed():
                yield from self.move('lift', 38, np.r_[self.book.xy, self.grip+self.lift])
                yield from self.hold('check', 10)
                if self.lifted():
                    local = self.obs['events']['scanned']
                    if local or (yield from self.read(station)):
                        if (yield from self.replace(station, local)):
                            yield from self.hold('verify', 9)
                            result = yield from self.observe(rack, 'verify', 14)
                            if self.obs['events']['scanned'] and (
                                result is None or (np.all(abs(result.xy-self.origin) < [.010, .008])
                                                   and abs(result.yaw) < .12)):
                                return
                            continue
            # Empty hand: open in place, remeasure only after clearing the view.
            self.cmd = np.asarray(self.obs['cmd'], float).copy()
            yield from self.move('backoff', 22, hand=self.pre)
            if self.point[2] < self.grip+.103:
                yield from self.move('clear', 32, np.r_[self.book.xy, self.grip+.105])
            yield from self.hold('verify', 10)
