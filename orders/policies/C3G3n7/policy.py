"""C3, xArm7 + XHand.  Only the initial live cmd and public order are inputs.

All task-space lengths below are mm except at the MuJoCo boundary.  The
collision-free kinematic model and two pad point sets are made by build_kin.py.
"""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot


BUNDLE = Path(__file__).resolve().parent / "bundle"
DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])
PALM = 10                   # right_hand_link in kin.xml
PITCH = -.10
PALM_ROT = Rot.from_rotvec([PITCH, 0, 0]).as_matrix() @ DOWN
# (first joint, distal body) in order index, middle, ring, little
FINGERS = ((11, 18), (13, 21), (15, 24), (17, 27))


class Planner:
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / "kin.xml"))
        self.d = mj.MjData(self.m)
        self.thumb = np.load(BUNDLE / "pad21.npy", allow_pickle=False)
        self.finger = np.load(BUNDLE / "pad33.npy", allow_pickle=False)
        self.J = np.empty((6, 19))

    def ik(self, pos):
        """Solve for the palm, starting on the branch used for the previous target."""
        m, d, J = self.m, self.d, self.J
        q = d.qpos[:7]
        for _ in range(25):
            mj.mj_kinematics(m, d)
            delta = PALM_ROT @ d.xmat[PALM].reshape(3, 3).T
            e = np.concatenate([pos * .001 - d.xpos[PALM], Rot.from_matrix(delta).as_rotvec()])
            if e @ e < 1e-17:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], PALM)
            A = J[:, :7]
            dq = A.T @ np.linalg.solve(A @ A.T + 1e-7 * np.eye(6), e)
            q[:] += dq / max(1., np.max(abs(dq)) / .22)
        if e @ e > 1e-10 or np.any(q > m.jnt_range[:7, 1]) or np.any(q < m.jnt_range[:7, 0]):
            raise ValueError("Unreachable palm target")
        return q.copy()

    def pad_point(self, body, pad, side):
        """Point nearest the intended gripping plane, relative to the palm."""
        d = self.d
        mj.mj_kinematics(self.m, d)
        U = PALM_ROT @ d.xmat[PALM].reshape(3, 3).T
        V = U @ d.xmat[body].reshape(3, 3)
        local = pad[(pad @ (side * V[1])).argmax()]
        return V @ local + 1000 * (U @ (d.xpos[body] - d.xpos[PALM]))

    def compliance(self, pt, joint):
        """Approximate joint deflection in rad/N for a normal force along y."""
        d = self.d
        U = PALM_ROT @ d.xmat[PALM].reshape(3, 3).T
        lever = pt * .001 - U @ (d.xanchor[joint] - d.xpos[PALM])
        return np.cross(U @ d.xaxis[joint], lever)[1] / self.m.actuator_gainprm[joint, 0]

    def grasps(self, depth, force, z, idx):
        q = self.d.qpos
        q[7:] = [1.659, .1, 1.46, 0., .65, .7, 1., .6, .95, .65, .6, .75]
        thumb = self.pad_point(14, self.thumb, 1)
        self.offset = np.array([6., thumb[1] + depth / 2, thumb[2] - z])
        preload = np.zeros(19)
        preload[7:10] = [force * self.compliance(thumb, i) for i in range(7, 10)]
        for joint, body in FINGERS:
            # Flex at the base while keeping the distal orientation fixed.
            # All long fingers use the middle pad as a geometric approximation.
            clearance = 6 if joint == 17 else 0
            for _ in range(7):
                q[joint + 1] = 1.75 + PITCH - q[joint]
                p = self.pad_point(body, self.finger, -1)
                error = p[1] - thumb[1] - depth - clearance
                q[joint] += np.clip(error / 50, -.20, .20)
            if joint in (13, 15):
                for i in (joint, joint + 1):
                    preload[i] = -force * self.compliance(p, i)

        # Four postures. The index stabilizes the red part against rotation
        # around the thumb-middle axis when the ring finger lets go.
        touch = q[7:].copy()
        opened = touch.copy()
        opened[1] -= 9 / 65
        opened[4:] += [-9 / 55, 9 / 55] * 4
        both = touch + preload[7:]
        both[:3] = touch[:3] + 2 * preload[7:10]
        both[4] += idx
        red = both.copy()
        red[:3] = touch[:3] + preload[7:10]
        red[8:] = touch[8:] + [-10 / 55, 10 / 55] * 2
        return opened, touch, both, red

    def plan(self, o, force=2.7, z=13., idx=.085, gap=8., gy=-4., lateral=4., gain=1.35, drop_blue=25., shift=30.):
        order = o["order"]
        width, depth, height = np.array(order["drawings"][0][0][1]) * 1000
        stands = np.array(order["stands"]) * 1000
        ret = np.array(order["bins"]["return"]) * 1000
        goal = np.array(order["bins"]["goal"]) * 1000
        self.home = np.array(o["cmd"], dtype=float, copy=True)
        self.d.qpos[:] = self.home
        opened, touch, both, red = self.grasps(depth, force, z, idx)

        # Waypoints refer to a virtual point between the parts. At return,
        # center the blue part in the tray. Approach the green stand with
        # extra room for the held part and the shared thumb before closing.
        start = stands[:2, :2].mean(axis=0)
        pickup = [*start, stands[0, 4] + height / 2]
        above = [*start, 140.]
        ret_xy = [ret[0] - (stands[1, 0] - stands[0, 0]) / 2, ret[1]]
        # Move red away as blue falls, keeping the red corner above the rim.
        put = [*ret_xy, ret[4] + height / 2 + drop_blue]
        transit = [*ret_xy, 140.]
        x, y = stands[2, :2]
        x -= (width + gap) / 2
        pickup_z = stands[2, 4] + height / 2
        end = [*goal[:2], 140.]
        drop = [*goal[:2], goal[4] + height / 2 + 9]
        # Increase the load on the outer pinch for the second handoff.
        pair = both.copy()
        pair[:3] += (gain - 1) * (both[:3] - red[:3])
        pair[8:10] += (gain - 1) * (both[8:10] - touch[8:10])
        self.nodes = [
            ("approach", 65, above, opened),
            ("lower", 38, pickup, opened),
            ("align", 20, pickup, touch),
            ("clamp", 16, pickup, both),
            ("lift", 40, above, both),
            ("carry", 82, transit, both),
            ("lower_blue", 52, put, both),
            ("return", 16, [put[0] - shift, put[1], put[2]], red),
            ("raise", 48, transit, red),
            ("travel", 81, [x - lateral, y + gy, 140.], red),
            ("lower_green", 45, [x - lateral, y + gy, pickup_z], red),
            ("insert", 16, [x, y + gy, pickup_z], red),
            ("grasp", 23, [x, y, pickup_z], pair),
            ("relift", 44, [x, y, 140.], pair),
            ("carry_pair", 90, end, pair),
            ("lower_pair", 56, drop, pair),
            ("release", 22, drop, opened),
            ("retract", 55, end, opened),
            ("done", 60, end, opened),
        ]
        self.index = self.frame = 0
        self.d.qpos[:] = self.home
        self.approach = np.concatenate([self.ik(above - self.offset), opened])
        return self

    def next(self):
        # Progress by accepted decisions. A slow call stretches the path instead
        # of skipping a target. Only approach interpolates arm joint angles.
        name, n, pos, hand = self.nodes[self.index]
        self.frame += 1
        t = min(1., self.frame / n)
        a = t * t * (3 - 2 * t)
        if self.index == 0:
            out = (1 - a) * self.home + a * self.approach
        else:
            _, _, p0, h0 = self.nodes[self.index - 1]
            # Unload blue before accelerating the palm sideways. Otherwise
            # blue can inherit the sideways velocity and rebound into red.
            travel = a
            if name == "return":
                u = max(0., (self.frame - 2) / (n - 2))
                travel = u * u * (3 - 2 * u)
            xyz = (1 - travel) * np.asarray(p0) + travel * np.asarray(pos)
            out = np.concatenate([self.ik(xyz - self.offset), h0 * (1 - a) + hand * a])
        if self.frame >= n and self.index + 1 < len(self.nodes):
            self.index += 1
            self.frame = 0
        return out, name


class Policy:
    streams = ()

    def __init__(self):
        self.pl = Planner()

    def step(self, o):
        if not hasattr(self.pl, "nodes"):
            self.pl.plan(o)
        return self.pl.next()
