"""C1 delivery with a three-finger pinch across the two outer faces.

Only the initial command and the drawing/fixture information are needed.
Each invocation advances one reference sample, even after a scheduling delay.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


BUNDLE = Path(__file__).resolve().parent / "bundle"
DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
# Turn the finger row along world Y and the closing direction along X.
TURN = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])


class Arm:
    """Damped local IK from the previous arm target, using only seven hinges."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / "arm.xml"))
        self.d = mj.MjData(self.m)
        self.palm = self.m.body("right_hand_link").id
        self.J = np.empty((6, 7))
        self.reg = 1.e-6 * np.eye(6)

    def solve(self, position, rotation, seed):
        m, d, i, J = self.m, self.d, self.palm, self.J
        d.qpos[:] = seed
        error = np.empty(6)
        for _ in range(30):
            mj.mj_kinematics(m, d)
            error[:3] = position - d.xpos[i]
            relative = rotation @ d.xmat[i].reshape(3, 3).T
            error[3:] = Rotation.from_matrix(relative).as_rotvec()
            if error @ error < 1.e-16:
                return d.qpos.copy()
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            delta = J.T @ np.linalg.solve(J @ J.T + self.reg, error)
            d.qpos[:] += delta / max(1., max(abs(delta)) / .25)
        raise ValueError("C1 wrist target outside the calibrated workspace")


def contact_reference(table, width_mm):
    """Interpolate the pad geometry for the pair with the loading gap closed."""
    knots = sorted(map(int, table))
    index = int(np.clip(np.searchsorted(knots, width_mm), 1, len(knots)-1))
    lo, hi = knots[index-1:index+1]
    a, b = table[str(lo)], table[str(hi)]
    t = np.clip((width_mm - lo) / (hi - lo), 0., 1.)

    def lerp(field):
        return (1. - t) * np.asarray(a[field]) + t * np.asarray(b[field])

    rotation = TURN @ Rotation.from_rotvec([lerp("pitch"), 0, 0]).as_matrix() @ DOWN
    offset = TURN @ lerp("center") * .001
    return rotation, offset, lerp("q"), lerp("normal"), lerp("preload")


def blend(i, steps):
    """Cubic time law with zero endpoint velocities."""
    u = i / steps
    return u * u * (3. - 2. * u)


class Policy:
    streams = ()

    def __init__(self):
        self.arm = Arm()
        self.table = json.loads((BUNDLE / "contacts.json").read_text())
        self.plan = None
        # The force parameter scales a stiffness-based displacement estimate.
        # Contact compliance makes the actual normal force smaller.
        self.force = 3.
        self.above = .006
        self.drop = .004
        self.travel = 132

    def motion(self, order, start):
        width, _, height = order["drawings"][0][0][1]
        rotation, offset, closed, normal, load = contact_reference(self.table, 2000 * width)
        stands = np.asarray(order["stands"])
        x, y = stands[:, :2].mean(0)
        u, v, _, _, floor, _ = order["bins"]["goal"]

        # The desired pad centroid is 6 mm above the block centre. All arm
        # waypoints below refer to the palm, so subtract the rotated pad offset.
        pick = np.array([x, y, stands[0, 4] + height/2 + self.above]) - offset
        place = np.array([u, v, floor + height/2 + self.above + self.drop]) - offset
        hover = pick + [0, 0, .104]
        lifted = pick + [0, 0, .054]
        across = lifted + [u-x, v-y, 0]
        away = place + [0, 0, .144]

        # 'normal' moves each side 1 mm inward with little tangential motion.
        # Start the last 3 mm per side slowly. The stand gap takes up 1.5 mm
        # per side and the remaining clearance accommodates placement error.
        near = closed - 3. * normal
        spread = near.copy()
        spread[1] -= .11
        spread[[6, 8]] -= .097
        squeeze = closed + self.force * load

        arm = self.arm.solve(hover, rotation, start[:7])
        ready = np.concatenate((arm, spread))
        for i in range(1, 91):
            yield start + (ready-start) * blend(i, 90), "orient"

        position, fingers = hover, spread
        stages = [
            ("descend", 64, pick, spread),
            ("align", 18, pick, near),
            ("close", 25, pick, closed),
            ("load", 14, pick, squeeze),
            ("lift", 48, lifted, squeeze),
            ("carry", self.travel, across, squeeze),
            ("lower", 57, place, squeeze),
            ("unload", 12, place, closed),
            ("loosen", 15, place, near),
            ("open", 16, place, spread),
            ("withdraw", 66, away, spread),
        ]
        for name, steps, target, hand in stages:
            change = target - position
            translate = bool(np.any(change))
            for i in range(1, steps+1):
                f = blend(i, steps)
                if translate:
                    arm = self.arm.solve(position + change*f, rotation, arm)
                cmd = np.concatenate((arm, fingers + (hand-fingers)*f))
                yield cmd, name
            position, fingers = target, cmd[7:]

        while True:
            yield cmd, "done"

    def step(self, o):
        if self.plan is None:
            self.plan = self.motion(o["order"], np.array(o["cmd"], dtype=float))
        return next(self.plan)
