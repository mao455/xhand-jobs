"""Calibrated tripod grasp and xArm kinematics. Motion in metres."""

from functools import lru_cache
from pathlib import Path
import numpy as np
import mujoco as mj
from robot import DOWN, PALM, rx, rz, Robot

# 26:2:40 mm opposing plane separation. Thumb swivel/flexion, middle
# and ring proximal angles, tool origin y and z in the pitched hand.
FITS = np.array(
    [
        (1.580369, 0.776740, 0.982583, 0.949152, 80.376512, -139.250303),
        (1.580252, 0.777233, 0.958383, 0.924987, 81.416026, -139.228968),
        (1.579788, 0.779161, 0.932851, 0.899470, 82.570276, -139.145502),
        (1.578899, 0.782779, 0.905739, 0.871792, 83.859166, -138.988408),
        (1.577404, 0.788641, 0.876072, 0.841806, 85.325076, -138.736149),
        (1.575085, 0.797237, 0.843502, 0.809159, 87.003797, -138.371965),
        (1.571558, 0.809384, 0.807552, 0.771752, 88.953524, -137.852805),
        (1.565838, 0.827512, 0.764265, 0.726126, 91.351271, -137.065465),
    ]
)
PITCH = rx(-0.35) @ DOWN


class Grasp:
    def __init__(self, width, opening=3.2):
        u = np.clip((width * 1000 - 26) / 2, 0, 7)
        i = min(int(u), 6)
        a, b, m, r, y, z = FITS[i] + (u - i) * (FITS[i + 1] - FITS[i])
        self.origin = np.array([6, y, z]) * 0.001
        h = np.array([a, b, 0.22, 0, 0.025, 0.025, m, 0.56, r, 0.56, 0.025, 0.025])
        self.touch = h
        self.spread = h.copy()
        self.spread[[1, 6, 8]] -= opening / 82
        self.hold = h.copy()
        self.hold[[1, 6, 8]] += [0.022, 0.01144, 0.01144]


class Kin(Robot):
    def __init__(self):
        self.m = mj.MjModel.from_binary_path(
            str(Path(__file__).resolve().parent / "bundle/arm.mjb")
        )
        self.d = mj.MjData(self.m)
        self.idx = self.m.body(PALM).id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, 19))
        self.mesh = []
        for i in range(self.m.ngeom):
            if not self.m.geom(i).name.startswith("right_hand_"):
                continue
            g = self.m.geom_dataid[i]
            k = self.m.mesh_vertadr[g]
            self.mesh.append(
                (i, self.m.mesh_vert[k : k + self.m.mesh_vertnum[g]].astype(float))
            )

    def profile(self, hand, origin):
        # Lower envelope of the hand for testing a vertical approach.
        d = self.d
        d.qpos[:] = self.home()
        d.qpos[7:] = hand
        mj.mj_fwdPosition(self.m, d)
        points = np.vstack(
            [v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] for i, v in self.mesh]
        )
        v = (points - d.xpos[self.idx]) @ (
            PITCH @ d.xmat[self.idx].reshape(3, 3).T
        ).T - origin
        v = v[v[:, 2] < 0.080]
        v = v[np.argsort(v[:, 2])]
        inds = np.unique(
            np.round(v[:, :2] / 0.002).astype(int), axis=0, return_index=True
        )[1]
        return v[inds]

    @lru_cache(maxsize=32)
    def grasp(self, width, opening=3.2):
        g = Grasp(width, opening)
        g.cloud = self.profile(g.spread, g.origin)
        return g

    def orient(self, g, yaw):
        self.R = rz(yaw) @ PITCH
        self.offset = rz(yaw) @ g.origin
        self.local = PITCH.T @ g.origin

    def solve(self, xyz, seed):
        return self.ik(xyz - self.offset, self.R, seed)

    def tcp(self, q):
        p, R = self.fk(q)
        return p + R @ self.local
