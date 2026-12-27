"""C3: shared thumb, independently loaded middle/index and ring fingers."""
from pathlib import Path
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


BUNDLE = Path(__file__).resolve().parent / "bundle"


class PalmIK:
    """Damped least-squares inverse kinematics, seeded at the previous waypoint."""
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / "arm.xml"))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body("right_hand_link").id
        self.jac = np.zeros((6, 7))
        self.reg = 1e-6 * np.eye(6)

    def solve(self, pos, orientation, seed):
        m, d, j, i = self.m, self.d, self.jac, self.palm
        d.qpos[:] = seed[:7]
        for _ in range(30):
            mj.mj_kinematics(m, d)
            delta = orientation @ d.xmat[i].reshape(3, 3).T
            err = np.r_[pos - d.xpos[i], Rotation.from_matrix(delta).as_rotvec()]
            if err @ err < 1e-16:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, j[:3], j[3:], i)
            step = j.T @ np.linalg.solve(j @ j.T + self.reg, err)
            lower, upper = m.jnt_range.T
            d.qpos[:] = np.clip(d.qpos + step / max(1., np.max(abs(step)) / .25),
                                lower + .0001, upper - .0001)
        return d.qpos.copy()


def postures(pads, width):
    # Contact pose and linearised servo deflection per unit nominal pad force.
    # Interpolate between the three measured sections for intermediate widths.
    u = np.clip((width * 1000 - 36) / 2, 0., 2.)
    k = min(1, int(u))
    offset, hand, dq = [(1 - (u-k)) * np.asarray(a) + (u-k) * np.asarray(b)
                        for a, b in zip(pads[str(36+2*k)], pads[str(38+2*k)])]
    opened = hand.copy()
    opened[[1, 6, 8]] -= [.10, .08, .08]
    paired = hand + 9. * dq
    paired[:3] += 9. * dq[:3]
    red = paired.copy()
    red[:3] -= 9. * dq[:3]
    red[8:10] = opened[8:10]
    for h in (opened, paired, red):
        # Index supplies a third contact to prevent rotation about the pinch axis.
        h[3] = .085
        h[4:6] = h[6:8]
        h[4] += .005
    replaced = paired.copy()
    replaced[[1, 8]] += .008
    return offset, opened, paired, red, replaced


def program(order, ik, pads):
    length, width, height = order['drawings'][0][0][1]
    off, opened, paired, red, replaced = postures(pads, width)
    down = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
    orient = Rotation.from_rotvec([pads['ang'], 0., 0.]).as_matrix() @ down
    stations = np.asarray(order['stands'])
    z = stations[0, 4] + height / 2 + .014
    start = np.r_[stations[:2, :2].mean(axis=0), z]
    half_pitch = (length + .003) / 2
    collect = np.r_[order['bins']['return'][:2], z] - [half_pitch, 0., 0.]
    supply = np.r_[stations[2, :2], z] - [half_pitch+.0042, .003, -.003]
    goal = np.r_[order['bins']['goal'][:2], z]
    q = np.asarray(pads['home'])

    def move(n, p, hand, phase):
        nonlocal q
        initial = q
        target = np.r_[ik.solve(p - off, orient, q), hand]
        for i in range(1, n+1):
            u = i / n
            u = u*u*(3 - 2*u)
            q = (1 - u)*initial + u*target
            yield q, phase

    yield from move(36, start + [0, 0, .063], opened, 'approach')
    yield from move(28, start, opened, 'lower')
    yield from move(10, start, opened, 'settle')
    yield from move(18, start, paired, 'close')
    yield from move(10, start, paired, 'preload')
    yield from move(23, start + [0, 0, .04], paired, 'lift')
    yield from move(54, collect + [0, 0, .025], paired, 'first')
    yield from move(14, collect, paired, 'return')
    yield from move(8, collect, red, 'release_blue')
    # Separate laterally while blue settles, to keep red clear of its top corner.
    yield from move(8, collect - [.006, 0, 0], red, 'separate')
    yield from move(6, collect - [.006, 0, 0], red, 'hold_red')
    yield from move(24, collect + [0, 0, .075], red, 'up')
    # Descend short of the green block. Close the lateral gap only at grasp height.
    yield from move(45, supply + [-.011, 0, .075], red, 'cross')
    yield from move(30, supply - [.011, 0, 0], red, 'lower_green')
    yield from move(12, supply, red, 'align')
    supply[1] += .002
    yield from move(14, supply, replaced, 'grasp_green')
    yield from move(10, supply, replaced, 'preload_green')
    yield from move(20, supply + [0, 0, .04], replaced, 'lift_green')
    yield from move(60, goal + [0, 0, .02], replaced, 'second')
    yield from move(24, goal - [0, 0, .015], replaced, 'goal')
    yield from move(10, goal - [0, 0, .015], opened, 'open')
    yield from move(10, goal - [0, 0, .015], opened, 'clear')
    yield from move(30, goal + [0, 0, .09], opened, 'retract')
    while True:
        yield q, 'done'


class Policy:
    streams = ()

    def __init__(self):
        self.pads = json.loads((BUNDLE / "pads.json").read_text())
        self.ik = PalmIK()
        self.commands = None

    def step(self, o):
        if self.commands is None:
            self.commands = program(o['order'], self.ik, self.pads)
        return next(self.commands)
