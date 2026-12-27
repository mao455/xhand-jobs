"""Block observation and collision tests for top-down pinch candidates."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np

from motion import DOWN, HOME, Arm, Grasp, rx, rz


class Block:
    def __init__(self, item):
        self.key = item["id"]
        self.p = np.asarray(item["p"], float)
        self.R = np.asarray(item["R"], float).reshape(3, 3)
        self.half = np.asarray(item["boxes"][0]["half"], float)
        self.aabb = np.abs(self.R) @ self.half
        self.top = self.p[2] + self.aabb[2]
        self.vertical = int(np.argmax(abs(self.R[2])))
        self.flat = abs(self.R[2, self.vertical]) > 0.999
        self.height = self.half[self.vertical] * 2
        self.faces = []
        for k, u in enumerate(self.R.T):
            if k != self.vertical:
                yaw = np.arctan2(-u[0], u[1])
                self.faces.extend(
                    (round(2e3 * self.half[k]), a)
                    for a in (yaw, yaw - np.copysign(np.pi, yaw))
                )

    def inside(self, b):
        return (
            np.all(
                abs(self.p[:2] - b[:2]) + self.aabb[:2]
                <= np.array(b[2:4]) * 0.5 + 0.001
            )
            and self.p[2] - self.aabb[2] >= b[4] - 0.001
        )


def observe(geometry):
    obs = []
    for it in geometry:
        if len(it["boxes"]) == 1 and 0.012 < max(it["boxes"][0]["half"]) < 0.023:
            obs.append(Block(it))
    return obs


def obstacles(bins):
    result = []
    for x, y, length, b, z, h in bins.values():
        for s in (-1, 1):
            result.append(
                (
                    np.array([x + s * (length + 0.005) / 2, y, z + h / 2]),
                    np.array([0.0025, b / 2, h / 2]),
                    np.eye(3),
                )
            )
            result.append(
                (
                    np.array([x, y + s * (b + 0.005) / 2, z + h / 2]),
                    np.array([length / 2 + 0.005, 0.0025, h / 2]),
                    np.eye(3),
                )
            )
    return result


class Clearance:
    """Use a movable box in an isolated arm model to measure finger clearance."""

    def __init__(self):
        self.hand = arm = Arm()
        self.grasps = {w: Grasp(arm, w) for w in range(26, 41, 2)}
        self.cache = {}

    def shape(self, g, opening):
        key = (g.w, opening)
        arm = self.hand
        if key not in self.cache:
            arm.check(np.r_[HOME, g.neutral + opening * g.opening])
            W = arm.rot @ rx(-g.angle)
            bottom = arm.pos + W @ g.rel
            d = arm.d
            low = []
            for i in range(10, 51):
                m = arm.m
                j = m.geom_dataid[i]
                start = m.mesh_vertadr[j]
                v = m.mesh_vert[start : start + m.mesh_vertnum[j]]
                v = (
                    (v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - bottom)
                    @ W
                    @ DOWN.T
                )
                if v[:, 2].min() < 0.073:
                    low.append((i, v.min(0), v.max(0)))
            ids, lo, hi = map(np.array, zip(*low))
            self.cache[key] = (
                bottom,
                W @ DOWN.T,
                ids,
                lo,
                hi,
                d.geom_xpos.copy(),
                d.geom_xmat.copy(),
            )
        return self.cache[key]

    def gap(self, g, opening, yaw, tip, obs, bound=0.009):
        bottom, B, ids, lo, hi, loc, mat = self.shape(g, opening)
        d, m = self.hand.d, self.hand.m
        d.geom_xpos[:] = loc
        d.geom_xmat[:] = mat
        A = rz(yaw)
        # Lift each obstacle top along the approach in gripper coordinates.
        # Include the empty volume below high obstacles in the swept test.
        nearest = bound
        for p, h, R in obs:
            r = A.T @ R
            x = A.T @ (p - tip)
            span = abs(r) @ h
            if x[2] + span[2] < -0.002:
                continue
            change = (
                max(0.0, (x[2] - span[2] + 0.005) / 2) if abs(R[2, 2]) > 0.9999 else 0.0
            )
            x[2] -= change
            span[2] += change
            close = np.maximum(lo - x - span, x - span - hi).max(axis=1) < nearest
            if not close.any():
                continue
            d.geom_xpos[0] = B @ x + bottom
            d.geom_xmat[0] = (B @ r).ravel()
            m.geom_size[0] = h
            m.geom_size[0, 2] += change
            for i in ids[close]:
                nearest = min(nearest, mj.mj_geomDistance(m, d, int(i), 0, bound, None))
        return nearest

    def choices(self, bs, bins, depth=0.019, opening=2.0):
        walls = obstacles(bins)
        choices = []
        for b in bs:
            if not b.flat:
                continue
            near = [
                v for v in bs if v != b and np.linalg.norm(b.p[:2] - v.p[:2]) < 0.21
            ]
            if any(
                v.p[2] > b.p[2] + 0.017 and np.linalg.norm(b.p[:2] - v.p[:2]) < 0.037
                for v in near
            ):
                continue
            obs = [(v.p, v.half, v.R) for v in near] + walls
            tip = b.p.copy()
            tip[2] = b.top - depth
            for w, yaw in b.faces:
                g = self.grasps[w]
                gap = self.gap(g, opening, yaw, tip, obs)
                choices.append(
                    SimpleNamespace(
                        b=b, g=g, yaw=yaw, tip=tip, gap=gap, opening=opening
                    )
                )
        return choices
