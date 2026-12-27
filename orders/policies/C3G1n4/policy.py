"""C3 dual pinch and exchange. Deployment uses the public order and empty arm only."""
import numpy as np
from scipy.interpolate import CubicSpline

from robot import DOWN, Robot, rx

PITCH = -0.12
ORIENTATION = rx(PITCH) @ DOWN


def grips(depth):
    """Joint targets for one stock depth (world y, in metres).

    Use mm for the finger geometry. The thumb pad spans the facing edges
    of both blocks. The index props the outer end of red throughout the
    exchange. The middle and ring fingers oppose the two halves of the pad.
    """
    knuckle = np.array([107.7, 108.2, 105.2, 102.2])
    y = knuckle * np.cos(PITCH) + 6.5 * np.sin(PITCH)
    depth_mm = 1000 * depth
    contact = 74.0 + depth_mm - 0.4

    def fingers(target):
        # Hold distal inclination fixed. 19.75 is the projected pad offset.
        proximal = np.arccos((target - y + 19.75) / 55.8) + PITCH
        return np.column_stack((proximal, 1.67 - PITCH - proximal))

    pad = fingers(contact)
    per_mm = fingers(contact - 1.0) - pad
    spread = fingers(contact + 7.0)
    thumb = np.array([1.67, 0.10, 1.54])
    # Servo offsets estimated from the finger moment arms and joint kp.
    thumb_load = 5.0 * np.array([0.0002, 0.0033, 0.0008])
    flex_load = np.array([0.0047, 0.0034])
    loaded = pad + 5.0 * flex_load
    loaded[0] = pad[0] + per_mm[0] * (5.0 + 0.15 * (40.0 - depth_mm))
    loaded[3] = pad[3] - 6.0 * per_mm[3]

    def hand(t, others):
        return np.r_[t, 0.09, others.ravel()]

    opened = hand(thumb - [0, 0.106, 0], spread)
    pad[[0, 3]] = loaded[[0, 3]]
    touch = hand(thumb, pad)
    pair = hand(thumb + 2 * thumb_load, loaded)

    red = loaded.copy()
    red[2:] = spread[2:]
    # Narrow stock tends to rotate down on the index side after release.
    red[0] += per_mm[0] * (0.55 * (40.0 - depth_mm) / 4.0)
    solo = hand(thumb + thumb_load, red)

    # Green sits farther out along the thumb, so close the ring a little more.
    loaded[2] += 2.0 * flex_load
    replacement = hand(thumb + 2 * thumb_load, loaded)
    red[2] += 0.25 * (loaded[2] - red[2])
    aligned = hand(thumb + thumb_load, red)
    return opened, touch, pair, solo, aligned, replacement


def waypoints(order):
    """Return (duration in ticks, palm position, fingers, phase) in sequence."""
    width, depth, height = order['drawings'][0][0][1]
    first, second, supply = order['stands']
    x, y = (np.array(first[:2]) + second[:2]) * 0.5
    z = first[4] + height / 2
    half_pitch = (width + 0.003) / 2
    tray = order['bins']['return']
    bx, by = tray[0] - half_pitch, tray[1]
    gx = supply[0] - half_pitch - 0.0024
    gy, gz = supply[1], supply[4] + height / 2
    finish = order['bins']['goal'][:2]
    offset = np.array([6.0, 74.0 + depth * 500, -100.0]) * 0.001
    opened, touch, pair, solo, aligned, replacement = grips(depth)
    moves = []

    def go(ticks, point, hand, phase):
        moves.append((ticks, np.asarray(point) - offset, hand, phase))

    go(55, [x, y, 0.162], opened, 'above')
    go(42, [x, y, z], opened, 'lower')
    go(12, [x, y, z], opened, 'wait')
    go(16, [x, y, z], touch, 'touch')
    go(9, [x, y, z], pair, 'squeeze')
    go(10, [x, y, z], pair, 'ready')
    go(30, [x, y, 0.123], pair, 'lift')
    go(72, [bx, by, 0.123], pair, 'run')
    go(32, [bx, by, 0.066], pair, 'desc')
    go(10, [bx, by, 0.066], pair, 'return')
    go(12, [bx, by, 0.066], solo, 'blue')
    go(12, [bx, by, 0.066], solo, 'red')
    go(36, [bx, by, 0.137], solo, 'up')

    # Lower with extra clearance on both axes. Only bring the red block
    # alongside green once their centres are at the same height.
    approach = [gx - 0.0026, gy - 0.004]
    go(60, [*approach, 0.137], solo, 'switch')
    go(36, [*approach, gz], solo, 'lower2')
    go(12, [*approach, gz], solo, 'wait2')
    go(13, [gx, gy + 0.0002, gz], aligned, 'align')
    go(17, [gx, gy + 0.0018, gz], replacement, 'green')
    go(15, [gx, gy + 0.0018, gz], replacement, 'ready2')
    go(30, [gx, gy + 0.0018, 0.123], replacement, 'lift2')
    go(78, [*finish, 0.123], replacement, 'run2')
    go(36, [*finish, 0.057], replacement, 'desc2')
    go(10, [*finish, 0.057], replacement, 'goal')
    go(14, [*finish, 0.057], opened, 'release')
    go(12, [*finish, 0.057], opened, 'end')
    go(48, [*finish, 0.164], opened, 'withdraw')
    return moves


def segments(robot, order):
    """Solve each translation along a Cartesian line, then time-scale at 60 Hz."""
    q = robot.home()
    last = None
    knots = np.linspace(0, 1, 9)
    for ticks, pos, hand, phase in waypoints(order):
        u = np.arange(1, ticks + 1)[:, None] / ticks
        u = u**3 * (10 + u * (-15 + 6 * u))
        if last is None:
            # Transition from the empty home configuration in joint space.
            target = robot.ik(pos, ORIENTATION, q)
            arm = q[:7] + (target - q[:7]) * u
        elif np.array_equal(pos, last):
            arm = np.broadcast_to(q[:7], (ticks, 7))
        else:
            path = [q[:7]]
            for t in knots[1:]:
                path.append(robot.ik(last + (pos - last) * t, ORIENTATION, path[-1]))
            arm = CubicSpline(knots, path)(u[:, 0])
        commands = np.column_stack((arm, q[7:] + (hand - q[7:]) * u))
        yield [(cmd, phase) for cmd in commands]
        q = commands[-1]
        last = pos


class Policy:
    streams = ()

    def __init__(self):
        self.robot = Robot()
        self.planner = None
        self.queue = []
        self.tick = 0
        self.complete = False

    def step(self, o):
        # Prepare one segment per call during the empty approach. After
        # grasping, playback is constant time and advances by applied requests.
        if not self.complete:
            if self.planner is None:
                self.planner = segments(self.robot, o['order'])
            block = next(self.planner, None)
            if block is None:
                self.complete = True
            else:
                self.queue.extend(block)
        if self.tick >= len(self.queue):
            return self.queue[-1][0].copy(), 'done'
        target, phase = self.queue[self.tick]
        self.tick += 1
        return target.copy(), phase
