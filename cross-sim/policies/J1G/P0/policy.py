"""J1 controller. Only observations and the public robot model are used.

Acquire -> approach -> pinch -> test lift -> cross -> scan -> return ->
align -> insert -> unload -> withdraw -> verify. A missed pick backs out.
A missed scan gets a second height, then a new pick after replacement.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from archive_pose import measure, hand_pose
from robot import Robot, rz
from geometry import planes


def ramp(i, n):
    u = i / n
    return u**3 * (10 + u*(6*u - 15))


class Policy:
    chain_memory = True
    grip = .120      # nominal height of the pinch above the bottom
    lift = .112      # clear both short neighbours, stay in reader volume
    force = 6.0      # stiffness-based preload parameter, not measured force
    drop = .002      # residual clearance when releasing
    origin = None
    cycle = None

    def __init__(self):
        self.r = Robot()

    def step(self, o):
        self.obs = o
        if self.cycle != o['cycle'] or o['t'] == 0:
            self.cycle = o['cycle']
            if self.cycle == 1:
                self.origin = None
            self.cmd = np.asarray(o['cmd'], float).copy()
            self.plan = self.run(o['order'])
        phase = next(self.plan, 'done')
        return self.cmd.copy(), phase

    def hold(self, name, n):
        for _ in range(n):
            yield name

    def move(self, name, n, point=None, axes=None, hand=None):
        """Interpolate the grasp frame. Use the preceding solution as IK seed."""
        start, rot, fingers = self.point, self.axes, self.cmd[7:]
        delta = Rotation.from_matrix(axes @ rot.T).as_rotvec() if axes is not None else None
        for i in range(1, n+1):
            f = ramp(i, n)
            if point is not None:
                self.point = start + f*(point-start)
            if axes is not None:
                self.axes = Rotation.from_rotvec(f*delta).as_matrix() @ rot
            if axes is not None or point is not None:
                arm = self.solve()
            else:
                arm = self.cmd[:7]
            h = fingers if hand is None else fingers + f*(hand-fingers)
            self.cmd = np.concatenate((arm, h))
            yield name

    def solve(self):
        return self.r.ik(self.point - self.axes @ self.offset,
                         self.axes @ self.palm, self.cmd)

    def approach(self, preload):
        b = self.book
        self.palm, self.offset, self.pre, self.contact, dq = planes(
            self.r, b.width, spacing=.008)
        self.closed = self.contact + preload*dq
        self.point = np.r_[b.xy, self.grip + .105]
        self.axes = rz(b.yaw)
        start = self.cmd
        goal = np.r_[self.solve(), self.pre]
        n = max(16, int(np.ceil(1.9 * np.max(abs(goal-start) /
                       np.array([.031]*7 + [.056]*12)))))
        for i in range(1, n+1):
            self.cmd = start + ramp(i, n)*(goal - start)
            yield 'approach'
        yield from self.move('lower', 43, np.r_[b.xy, self.grip])
        yield from self.hold('settle', 9)
        yield from self.move('pinch', 28, hand=self.closed)
        yield from self.hold('grip', 9)

    def opposed(self):
        err = self.cmd - self.obs['q']
        return err[8] > .002 and err[13] + err[15] > .003

    def scan(self, station):
        full = np.r_[station, self.grip + self.lift]
        yield from self.move('transfer', 86, full, np.eye(3))
        for _ in range(50):
            if self.obs['events']['scanned']:
                return
            yield 'scan'
        # Second reading at a different working distance.
        yield from self.move('resight', 32, full - [0., 0., .039])
        for _ in range(65):
            if self.obs['events']['scanned']:
                break
            yield 'rescan'
        yield from self.move('raise', 32, full)

    def replace(self):
        hover = np.r_[self.origin, self.grip + self.lift]
        yield from self.move('return', 86, hover, np.eye(3))
        # Let motion settle and let the delayed camera image catch up.
        yield from self.hold('inspect', 14)
        expected = np.r_[self.origin, self.book.height/2 + self.lift]
        pose = hand_pose(self.obs['target'], self.book, expected)
        if pose is not None:
            center, axes = pose
            corrected = expected + axes.T @ (hover - center)
            shift = np.clip(corrected-hover, [-.006, -.006, 0], [.006, .006, .020])
            yield from self.move('align', 23, hover + shift, axes.T)
        end = self.point - [0., 0., self.lift-self.drop]
        yield from self.move('insert', 60, end)
        yield from self.hold('land', 9)
        yield from self.move('unload', 10, hand=self.contact)
        yield from self.move('open', 22, hand=self.pre)
        yield from self.move('withdraw', 40, self.point + [0., 0., .105])
        yield from self.hold('verify', 10)

    def run(self, order):
        rack = np.asarray(order['rack'])
        station = np.asarray(order['station'])
        for attempt in range(3):
            if self.obs['t'] > 29.:
                return
            for _ in range(36):
                if self.obs['stamp'] >= 0:
                    self.book = measure(self.obs['target'], rack)
                    if self.book is not None:
                        break
                yield 'perceive'
            else:
                return
            if self.origin is None:
                self.origin = self.book.xy
            yield from self.approach(self.force + attempt*.6)
            if self.opposed():
                yield from self.move('lift', 50, np.r_[self.book.xy, self.grip+self.lift])
                yield from self.hold('check', 10)
                pc = self.obs['target']
                empty = len(pc) > 100 and np.quantile(pc[:, 2], .98) < .175
                if not empty or self.opposed():
                    yield from self.scan(station)
                    yield from self.replace()
                    result = measure(self.obs['target'], rack)
                    if self.obs['events']['scanned'] and (result is None or
                            (np.all(abs(result.xy - self.origin) < [.010, .008])
                             and abs(result.yaw) < .12)):
                        return
                    continue
            # No book between opposing pads. Reopen and remeasure.
            yield from self.move('backoff', 22, hand=self.pre)
            yield from self.move('clear', 40, np.r_[self.book.xy, self.grip+.105])
            yield from self.hold('verify', 10)
