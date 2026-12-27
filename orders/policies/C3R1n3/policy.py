"""C3 single-hand exchange. The only deployment inputs are order and cmd."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from arm_model import XML


# Nominally the palm faces down; rotate the broad surface of thumb link 1
# parallel to the rear faces of the two blocks.
DOWN = np.array([[-1., 0, 0], [0, 0, -1.], [0, -1., 0]])
ATTITUDE = (Rotation.from_rotvec([0, 0, .264]).as_matrix()
            @ Rotation.from_rotvec([.04, 0, 0]).as_matrix() @ DOWN)


class Arm:
    """Damped Jacobian inverse using the public arm geometry only."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_string(XML)
        self.d = mj.MjData(self.m)
        self.palm = self.m.body("right_hand_link").id
        self.J = np.empty((6, 7))
        self.reg = 1e-6 * np.eye(6)
        lo, hi = self.m.jnt_range.T
        self.lo, self.hi = lo + .0001, hi - .0001

    def solve(self, target, seed):
        m, d, i, J = self.m, self.d, self.palm, self.J
        q = d.qpos
        q[:] = seed
        for _ in range(30):
            mj.mj_kinematics(m, d)
            rot = ATTITUDE @ d.xmat[i].reshape(3, 3).T
            error = np.concatenate((target - d.xpos[i], Rotation.from_matrix(rot).as_rotvec()))
            if error @ error < 1e-16:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            dq = J.T @ np.linalg.solve(J @ J.T + self.reg, error)
            q[:] = np.clip(q + dq / max(1., np.max(abs(dq)) / .25), self.lo, self.hi)
        return q.copy()


def fingers(width_mm, thumb, red, other):
    """Offset the fingertips from tangent contact, in approximate mm.

    The middle finger grips red and the ring finger grips blue or green.
    Each works against its own side of the thumb. Index and little fingers
    keep 3 mm more clearance. Fit from the public collision hulls.
    """
    q = np.array([1.575, .018, -.173, 0., *np.zeros(8)])
    proximal = np.array([1.385, 1.504, 1.547, 1.590]) - (width_mm - 38.) / 55.
    q[4::2] = proximal
    q[5::2] = 2.42 - .04 - proximal
    q[1] += thumb / 51.
    q[4::2] += np.array([red - 3., red, other, other - 3.]) / 76.
    return q


def waypoints(order):
    """Return (decision count, phase, palm target in metres, hand angles)."""
    length, width, height = np.array(order["drawings"][0][0][1]) * 1000.
    stands = np.array(order["stands"]) * 1000.
    start = stands[:2, :2].mean(axis=0)
    fresh = stands[2, :2]
    recycle, goal = [np.array(order["bins"][b][:2]) * 1000. for b in ("return", "goal")]

    # Plan around the seam between the blocks. Here all lengths are mm.
    offset = np.array([-18.6, 40. + width / 2., 0.])
    pickup = stands[0, 4] + height + 65.
    release = 154.5  # leave the long thumb clear of the tray floor
    half_pitch = (length + 3.) / 2.
    opened = fingers(width, -6., -7., -7.)
    pair = fingers(width, .48, 1.65, 1.65)
    single = fingers(width, .48, 1.65, -8.)
    path = []

    def add(n, label, xy, z, hand):
        path.append((n, label, (np.r_[xy, z] - offset) * .001, hand))

    add(60, "over", start, 245., opened)
    add(37, "down", start, pickup, opened)
    add(10, "still", start, pickup, opened)
    add(23, "close", start, pickup, pair)
    add(10, "grip", start, pickup, pair)
    add(32, "lift", start, 226., pair)

    back = recycle - [half_pitch - 5., 0.]
    add(59, "first", back, 226., pair)
    add(30, "lower", back, release, pair)
    add(9, "steady", back, release, pair)
    # Peel away as blue falls. Red's two closing joints keep their preload.
    # Start relaxing the ring finger before pulling back so that the
    # outgoing block does not share the arm's sideways velocity.
    add(3, "loosen", back, release, pair + .15 * (single - pair))
    back = back - [13., 4.5]
    add(8, "return", back, release, single)
    add(13, "wait", back, release, single)
    add(38, "clear", back, 263., single)

    # Red inclines slightly under its own weight. Leave room on the way
    # down, then let the ring finger seat green against the common thumb.
    clearance = 7.2 + .25 * (length - 28.)
    take = fresh - [half_pitch + clearance, 2.4]
    add(60, "across", take, 263., single)
    add(43, "approach", take, pickup, single)
    add(12, "still2", take, pickup, single)
    add(24, "replace", take, pickup, pair)
    add(9, "grip2", take, pickup, pair)
    add(35, "lift2", take, 229., pair)

    add(65, "second", goal, 229., pair)
    add(33, "lower2", goal, release, pair)
    add(9, "steady2", goal, release, pair)
    add(16, "release", goal, release, opened)
    add(12, "wait2", goal, release, opened)
    add(45, "retreat", goal, 286., opened)
    return path


def motion(arm, order, initial):
    """Advance by one command per callback so delays never skip a waypoint."""
    q, hand = initial[:7], initial[7:]
    pos = None
    for n, label, target, grip in waypoints(order):
        # Approach from home in joint space. Subsequent moves are straight
        # in Cartesian space, with the preceding solution as the IK seed.
        entry = pos is None
        if entry:
            destination = arm.solve(target, q)
        translating = not entry and np.any(target != pos)
        for tick in range(1, n + 1):
            u = tick / n
            u = u * u * (3. - 2. * u)
            if entry:
                joints = q + (destination - q) * u
            else:
                if translating:
                    q = arm.solve(pos + (target - pos) * u, q)
                joints = q
            yield np.concatenate((joints, hand + (grip - hand) * u)), label
        if entry:
            q = destination
        pos, hand = target, grip


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.route = None

    def step(self, o):
        cmd = np.asarray(o["cmd"], dtype=float)
        if self.route is None:
            self.route = motion(self.arm, o["order"], cmd.copy())
        return next(self.route, (cmd, "done"))
