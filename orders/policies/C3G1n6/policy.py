"""C3 right-hand controller. Only the order is needed at deployment."""

from functools import lru_cache

import numpy as np

from robot import DOWN, Robot, rz


@lru_cache(maxsize=1)
def robot():
    # Calibrated robot-only kinematics. The IK seed is always explicit.
    return Robot()


def paths(order, *, red_z=56., zs=50., press=.012, yaw=.056):
    """Yield one absolute command per call. All Cartesian offsets below are mm."""
    arm = robot()
    stands = np.array(order['stands']) * 1000
    width, depth, height = np.array(order['drawings'][0][0][1]) * 1000
    recycle = np.array(order['bins']['return'][:2]) * 1000 + [0, 19]
    goal = np.array(order['bins']['goal'][:2]) * 1000 + [0, 24]
    top = stands[0, 4] + height
    # Leave room under the red block while it is inside the return tray.
    drop = height + 70

    # Finger group 1: thumb and index. In the DOWN frame the row of fingers
    # runs along +x. The opposing pads touch near x=-32, z=-78. Use the
    # index closing Jacobian (~71 mm/rad) to accommodate different depths.
    first = np.r_[stands[0, :2], top + red_z] - [-32, 93.33 + depth / 2, 0]
    index = .83 - (depth - 35.67) / 71
    touch = np.array([1.11, .30, 1.68, -.10, index, .96])
    apart = touch + [0, -.15, 0, 0, -.10, 0]
    # Approximate normal-load feedforward J^T F / kp for a 6 N preload.
    pinch = touch + 6. * np.array([0, .00214, -.00165, -.00064, .00416, .00332])

    # Finger group 2: the back of the ring finger opposes middle and little
    # fingertips. A small extra wrist rotation offsets their different reach.
    free = np.full(6, .30)
    turn = np.pi / 2 + yaw
    pressure = press + (30 - width) / 57
    grasp = np.array([.60 + pressure, 1.06, 1.77 - .013, .25, .47 + pressure, 1.19])
    spread = np.array([.60 - .085, 1.06 - .12, 1.90, .25, .47 - .085, 1.19 - .12])

    q = arm.home()
    pos = arm.fk(q)[0] * 1000
    heading = 0.

    def move(name, frames, dest=None, angle=None, pair=None, trio=None):
        """Cubic rest-to-rest palm and finger motion, with warm-started IK."""
        nonlocal pos, heading
        end = pos if dest is None else dest
        target_heading = heading if angle is None else angle
        hand = q[7:].copy()
        target = np.r_[hand[:6] if pair is None else pair,
                       hand[6:] if trio is None else trio]
        for tick in range(1, frames + 1):
            u = tick / frames
            s = u * u * (3 - 2 * u)
            if dest is not None or angle is not None:
                xyz = pos + s * (end - pos)
                rotation = rz(heading + s * (target_heading - heading)) @ DOWN
                q[:7] = arm.ik(xyz * .001, rotation, q)
            q[7:] = hand + s * (target - hand)
            yield q.copy(), name
        pos, heading = end, target_heading

    def palm(xy, z, clearance=0.):
        # Convert a desired blue/green pickup or delivery point to palm space.
        offset = np.array([16, 112 + width / 2 + clearance, 0])
        return np.r_[xy, z] - rz(turn) @ offset

    def pickup(xy, label):
        place = palm(xy, top + zs)
        yield from move('lower_' + label, 32, place)
        yield from move('align_' + label, 9, place, trio=(spread + grasp) / 2)
        yield from move('close_' + label, 10, place, trio=grasp)
        yield from move('lift_' + label, 25, palm(xy, top + zs + 53))

    # Take the red part alone. Rotate only once the bottom clears the stock.
    yield from move('above_red', 45, first + [0, 0, 75], pair=apart, trio=free)
    yield from move('down_red', 32, first)
    yield from move('pinch', 15, pair=pinch)
    yield from move('lift_red', 28, first + [0, 0, 81])
    blue, green = stands[1, :2], stands[2, :2]
    yield from move('turn', 71, palm(blue, top + zs + 78), turn, trio=spread)
    yield from pickup(blue, 'blue')

    # Red trails blue by about 47 mm. Keep both over the tray opening while
    # releasing only the trio. Clear the stock vertically before crossing.
    yield from move('return', 59, palm(recycle, 172))
    yield from move('deposit', 28, palm(recycle, drop))
    yield from move('exchange', 21, palm(recycle, drop, 2), trio=spread)
    yield from move('clear_return', 34, palm(recycle, top + zs + 70, 2), trio=spread)
    yield from move('above_green', 62, palm(green, top + zs + 60))
    yield from pickup(green, 'green')

    yield from move('to_goal', 61, palm(goal, 153))
    yield from move('settle', 18, palm(goal, drop))
    yield from move('release', 19, palm(goal, drop, 2), pair=apart, trio=spread)
    yield from move('withdraw', 40, pos + [0, 0, 132])
    while True:
        yield q.copy(), 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.path = None

    def step(self, o):
        # Advance by callback, so a delayed command never skips a waypoint.
        if self.path is None:
            self.path = paths(o['order'])
        return next(self.path)
