"""C3. One continuous red pinch and one independently operated exchange pinch."""
import numpy as np

from c3_data import OFFSETS, BASES, LIMITS, ORIENTATION, GRASPS

_OFFSET = np.asarray(OFFSETS)
_BASE = np.asarray(BASES)
_LO, _HI = np.asarray(LIMITS).T
_ROT = np.asarray(ORIENTATION)
_TABLE = np.asarray(GRASPS)
_DAMPING = 1.e-6 * np.eye(6)


def _arm(position, seed):
    """Follow a fixed palm orientation on the IK branch near the last command."""
    q = seed.copy()
    origins = np.empty((8, 3))
    axes = np.empty((7, 3))
    turn = np.tile(np.eye(3), (7, 1, 1))
    for _ in range(16):
        turn[:, 0, 0] = turn[:, 1, 1] = np.cos(q)
        turn[:, 1, 0] = np.sin(q)
        turn[:, 0, 1] = -turn[:, 1, 0]
        relative = _BASE[:7] @ turn
        frame = np.eye(3)
        origins[0] = _OFFSET[0]
        for i in range(7):
            frame = frame @ relative[i]
            axes[i] = frame[:, 2]
            origins[i+1] = origins[i] + frame @ _OFFSET[i+1]
        delta = _ROT @ (frame @ _BASE[7]).T
        skew = (delta - delta.T) * .5
        error = np.empty(6)
        error[:3] = position - origins[7]
        error[3:] = (skew[2, 1], skew[0, 2], skew[1, 0])
        if error @ error < 1.e-16:
            break
        jac = np.column_stack((np.cross(axes, origins[7] - origins[:7]), axes)).T
        update = jac.T @ np.linalg.solve(jac @ jac.T + _DAMPING, error)
        q += update / max(1., np.max(np.abs(update)) / .25)
        q = np.clip(q, _LO[:7] + .0001, _HI[:7] - .0001)
    return q


def _fingers(depth):
    # Each row contains palm-to-stock offset, open posture, preloaded posture.
    u = np.clip((depth - .036) / .002, 0., 2.)
    k = min(1, int(u))
    row = _TABLE[k] + (u - k) * (_TABLE[k+1] - _TABLE[k])
    offset, opened, loaded = row[:3], row[3:15], row[15:]
    single = loaded.copy()
    single[8:] = opened[8:]
    return offset, opened, loaded, single


def _ease(i, frames):
    t = i / frames
    return t * t * (3. - 2. * t)


def _sequence(order, initial):
    red, blue, green = np.asarray(order['stands'])
    back = np.asarray(order['bins']['return'])
    goal = np.asarray(order['bins']['goal'])
    _, depth, height = order['drawings'][0][0][1]
    offset, opened, loaded, single = _fingers(depth)
    # Use the midpoint of the two upper faces as the reference for the wrist.
    origin = .5 * (red[:2] + blue[:2])
    half_pitch = blue[:2] - origin
    unload = back[:2] - half_pitch + [.005, 0.]
    supply = green[:2] - half_pitch - [.004, 0.]
    finish = goal[:2]
    z0 = red[4]
    regrasp = green[4]
    release1, release2 = back[4] + .010, goal[4] + .010
    travel, clear = z0 + .056, z0 + .080

    def wrist(xy, z):
        return np.array([xy[0], xy[1], z + height]) - offset

    pose = np.r_[wrist(origin, z0 + .045), opened]
    arm = _arm(pose[:3], initial[:7])
    approach = np.r_[arm, opened]
    for i in range(1, 61):
        yield initial + _ease(i, 60) * (approach - initial), 'approach'

    # Times in decision frames. A late callback just pauses the sequence.
    def move(name, frames, xy, z, hand):
        nonlocal arm, pose
        dest = np.r_[wrist(xy, z), hand]
        step = dest - pose
        for i in range(1, frames+1):
            p = pose + _ease(i, frames) * step
            if np.any(step[:3]):
                arm = _arm(p[:3], arm)
            yield np.concatenate((arm, p[3:])), name
        pose = dest

    yield from move('descend', 40, origin, z0, opened)
    yield from move('align', 12, origin, z0, opened)
    yield from move('grip_rb', 25, origin, z0, loaded)
    yield from move('secure_rb', 6, origin, z0, loaded)
    yield from move('lift_rb', 39, origin, travel, loaded)
    yield from move('gate_rb', 93, unload, travel, loaded)
    yield from move('lower_blue', 36, unload, release1, loaded)
    yield from move('return_blue', 19, unload, release1, single)
    yield from move('raise_red', 39, unload, clear, single)
    yield from move('transfer_red', 77, supply, clear, single)
    yield from move('descend_red', 51, supply, regrasp, single)
    yield from move('align_green', 12, supply, regrasp, single)
    yield from move('grip_green', 25, supply, regrasp, loaded)
    yield from move('secure_rg', 6, supply, regrasp, loaded)
    yield from move('lift_rg', 39, supply, travel, loaded)
    yield from move('gate_rg', 93, finish, travel, loaded)
    yield from move('lower_rg', 42, finish, release2, loaded)
    yield from move('place_rg', 19, finish, release2, opened)
    yield from move('withdraw', 54, finish, z0 + .085, opened)
    while True:
        yield np.concatenate((arm, opened)), 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.sequence = None

    def step(self, o):
        if self.sequence is None:
            self.sequence = _sequence(o['order'], np.array(o['cmd'], dtype=float))
        return next(self.sequence)
