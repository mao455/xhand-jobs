"""C1. Clamp the pair along the line of the two pedestals and move it as one."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


# Palm-down frame from robot.py, tipped toward the fingers, then turned so
# that the thumb is on the +x end of the pair. All dimensions are in metres.
_DOWN = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
_TURN = Rotation.from_rotvec([0., 0., np.pi / 2]).as_matrix()
_PALM = _TURN @ Rotation.from_rotvec([-.26, 0., 0.]).as_matrix() @ _DOWN

# One block's x size, thumb rotation, thumb face y in the tipped frame,
# middle and ring finger joint pairs at zero gap between the blocks.
# Derived from mesh support points in development/inspect_hand.py.
_FIT = np.array([
    [.028, .160, .06414, .4404, 1.3996, .3554, 1.4846],
    [.030, .135, .06279, .4073, 1.3827, .3182, 1.4718],
    [.032, .112, .06152, .3966, 1.3134, .3061, 1.4039],
])
_CONTACT_HEIGHT = .006  # relative to the block centre
_RELEASE_GAP = .005     # nominal bottom to tray floor before opening


def grip(width):
    """Open shape, spring-loaded closure and palm-to-grasp displacement."""
    t, y, m1, m2, r1, r2 = (
        np.interp(width, _FIT[:, 0], column) for column in _FIT.T[1:]
    )
    touch = np.array([1.67, t, 1.77, 0., .30, .70, m1, m2, r1, r2, .28, .65])
    opened = touch.copy()
    opened[[1, 7, 9]] -= [.15, .22, .22]
    closed = touch.copy()
    # Bias the drives beyond geometric contact. Compliance of both the
    # contact and the joint servos determines the actual squeeze force.
    closed[[1, 6, 7, 8, 9]] += 3. * np.array([.0032, .0022, .0019, .0022, .0019])
    offset = _TURN @ np.array([.006, y + width, -.096])
    return opened, closed, offset


class Arm:
    """Palm IK using the calibrated, empty 7-axis chain only."""

    def __init__(self):
        path = Path(__file__).resolve().parent / "bundle" / "arm.xml"
        self.model = mj.MjModel.from_xml_path(str(path))
        self.data = mj.MjData(self.model)
        self.palm = self.model.body("right_hand_link").id
        self.jac = np.empty((6, 7))
        self.error = np.empty(6)
        self.damping = 1e-6 * np.eye(6)

    def solve(self, target, seed):
        # Damped least squares as in the supplied Robot.ik. Seed each
        # Cartesian step from the previous solution for branch continuity.
        m, d, k, jac, error = self.model, self.data, self.palm, self.jac, self.error
        d.qpos[:] = seed
        for _ in range(32):
            mj.mj_kinematics(m, d)
            error[:3] = target - d.xpos[k]
            delta = _PALM @ d.xmat[k].reshape(3, 3).T
            error[3:] = Rotation.from_matrix(delta).as_rotvec()
            if error @ error < 1e-16:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, jac[:3], jac[3:], k)
            step = jac.T @ np.linalg.solve(jac @ jac.T + self.damping, error)
            d.qpos[:] += step / max(1., np.max(np.abs(step)) / .25)
            lo, hi = m.jnt_range.T
            np.clip(d.qpos, lo + .0001, hi - .0001, out=d.qpos)
        return d.qpos.copy()


def waypoints(order):
    """Each tuple specifies duration in decisions, phase and endpoint."""
    x, y, _, _, top = np.mean(order["stands"], axis=0)
    gx, gy, _, _, floor, _ = order["bins"]["goal"]
    width, _, height = order["drawings"][0][0][1]
    opened, closed, offset = grip(width)
    pick = np.array([x, y, top + height / 2 + _CONTACT_HEIGHT]) - offset
    above = pick + [0., 0., .106]
    lift = pick + [0., 0., .057]
    across = lift + [gx - x, gy - y, 0.]
    place = pick + [gx - x, gy - y, floor - top + _RELEASE_GAP]
    return (
        (75, "approach", above, opened),
        (54, "descend", pick, opened),
        (12, "align", pick, opened),
        (36, "grip", pick, closed),
        (9, "hold", pick, closed),
        (40, "lift", lift, closed),
        (110, "carry", across, closed),
        (45, "lower", place, closed),
        (6, "settle", place, closed),
        (24, "release", place, opened),
        (54, "withdraw", place + [0., 0., .135], opened),
    )


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.path = None
        self.index = 0
        self.beat = 0

    def step(self, o):
        if self.path is None:
            self.path = waypoints(o["order"])
            self.home = np.array(o["cmd"], dtype=float)
            self.approach = self.arm.solve(self.path[0][2], self.home[:7])
        if self.index == len(self.path):
            return self.last, "done"

        # Advance on decisions, so a delayed command cannot skip a waypoint.
        length, phase, end, fingers = self.path[self.index]
        self.beat += 1
        u = self.beat / length
        f = u * u * (3. - 2. * u)
        if self.index == 0:
            q = self.home[:7] + f * (self.approach - self.home[:7])
            previous = self.home[7:]
        else:
            _, _, start, previous = self.path[self.index - 1]
            q = self.last[:7]
            if start is not end:
                q = self.arm.solve(start + f * (end - start), q)
        self.last = np.concatenate((q, previous + f * (fingers - previous)))
        if self.beat == length:
            self.index += 1
            self.beat = 0
        return self.last, phase
