"""C3 controller for the simulated xArm7 + right XHand.

Only the initial order/geometry, initial command and current joint feedback are
needed. The kinematics here have no scene objects and no dynamic state estimate.
"""
from pathlib import Path

import mujoco as mj
import numpy as np


BUNDLE = Path(__file__).resolve().parent / "bundle"
DOWN = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def ease(x):
    x = min(1., max(0., x))
    return x * x * (3. - 2. * x)


class Kin:
    """Link transforms from the public assembly, with a hull for each active pad."""

    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BUNDLE / "kin.xml"))
        self.d = mj.MjData(self.m)
        self.J = np.empty((6, 19))
        with np.load(BUNDLE / "pads.npz") as archive:
            self.pads = dict(archive)
        self.palm = self.m.body("right_hand_link").id
        self.p = self.d.xpos[self.palm]
        self.R = self.d.xmat[self.palm].reshape(3, 3)
        self.links = {
            key: self.m.body("right_hand_" + key + "_link2").id
            for key in self.pads
        }

    def ik(self, p, R, seed):
        # Successive targets have small relative rotations. The skew part of
        # R R_current^T gives sin(angle) * axis, with no Euler angle wrapping.
        m, d, J = self.m, self.d, self.J
        q = d.qpos[:7]
        q[:] = seed[:7]
        for _ in range(35):
            mj.mj_kinematics(m, d)
            A = R @ self.R.T
            e = np.array([*(p - self.p), .5 * (A[2, 1] - A[1, 2]),
                          .5 * (A[0, 2] - A[2, 0]), .5 * (A[1, 0] - A[0, 1])])
            if e @ e < 1e-18:
                break
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], self.palm)
            J7 = J[:, :7]
            v = J7.T @ np.linalg.solve(J7 @ J7.T + 1e-8 * np.eye(6), e)
            q[:] += v / max(1., np.max(abs(v)) / .15)
        return q.copy()

    def pad(self, key, R, sign):
        """Support point along signed y, relative to palm origin at orientation R."""
        i = self.links[key]
        U = R @ self.R.T
        a = U @ self.d.xmat[i].reshape(3, 3)
        b = U @ (self.d.xpos[i] - self.p)
        v = self.pads[key]
        return a @ v[np.argmax(v @ (sign * a[1]))] + b

    def fit(self, w, pitch=-.12, u=.10, v=1.62, f=1.95, xc=.006, diff=0):
        """Set the thumb between the parts, then match the two opposing fingers."""
        R = rx(pitch) @ DOWN
        h = self.d.qpos[7:]
        h[:] = [1.67, u, v, 0, .57, .75, 1., f-1., 1., f-1., .57, .75]
        # Local derivatives of lateral reach and finger gap are about 90
        # and -50 mm/rad respectively. Preserve distal finger inclination.
        for _ in range(5):
            mj.mj_kinematics(self.m, self.d)
            thumb = self.pad("thumb_rota", R, 1)
            h[0] += (xc - thumb[0]) / .09
        for _ in range(6):
            mj.mj_kinematics(self.m, self.d)
            thumb = self.pad("thumb_rota", R, 1)
            mid = self.pad("mid", R, -1)
            ring = self.pad("ring", R, -1)
            h[[6, 8]] += (np.array([mid[1], ring[1]]) - (thumb[1] + w + diff)) / .05
            h[[7, 9]] = f - h[[6, 8]]
        return R, h.copy(), np.array([thumb, mid, ring])

    def fit_index(self, h, R, y, width, bend):
        h[3] = bend
        h[4:6] = h[6:8]
        for _ in range(6):
            self.d.qpos[7:] = h
            mj.mj_kinematics(self.m, self.d)
            tip = self.pad("index_rota", R, -1)
            dh = (tip[1] - y - width) / .05
            h[4] += dh
            h[5] -= dh


class Policy:
    streams = ("geometry",)

    # Nominal preload coefficients. The actual force depends on compliance
    # and the contact locations. No force measurements are used.
    red_load = 3.5
    blue_load = 3.5
    green_load = 4.
    index_load = .88
    thumb_gain = 1.3
    contact_height = .011
    green_spacing = .005
    green_clearance = .0011

    def __init__(self):
        self.kin = Kin()
        self.n = 0
        self.acc = 0.
        self.ready = False

    def begin(self, o):
        order = o["order"]
        L, W, Z = order["drawings"][0][0][1]

        # Match anonymous geometry to the three known loading locations.
        objects = []
        for x, y, _, _, z in order["stands"]:
            expected = np.array([x, y, z + Z/2])
            obj = min(o["geometry"], key=lambda g: np.linalg.norm(np.asarray(g["p"]) - expected))
            objects.append(obj)
        p0, p1, pg = [np.array(g["p"]) for g in objects]
        r0, r1, rg = [np.asarray(g["R"]).reshape(3, 3) for g in objects]

        self.R, h, pads = self.kin.fit(W)
        thumb = pads[0]
        self.kin.fit_index(h, self.R, thumb[1], W, .056)
        self.h = h
        self.opened = h.copy()
        self.opened[1] -= .104
        self.opened[[4, 6, 8]] -= .12

        # C is the palm-to-gap vector at zero yaw. Align x and y to the two
        # inside corners on the thumb side, accounting for loading errors.
        self.C = np.array([.006, thumb[1] + W/2, thumb[2] - self.contact_height])
        self.start = (p0 + p1) / 2
        back0 = p0 + r0 @ [L/2, -W/2, 0]
        back1 = p1 + r1 @ [-L/2, -W/2, 0]
        self.start[:2] = (back0[:2] + back1[:2]) / 2 + [0, W/2]

        # Center blue over return. At goal center the pair. Leave 13 mm of
        # nominal free fall above the 6 mm tray bottom at both releases.
        bins = order["bins"]
        self.goal = np.array([*bins["goal"][:2], Z/2 + bins["goal"][4] + .013])
        self.drop = np.array([*bins["return"][:2], Z/2 + bins["return"][4] + .013])
        self.drop[0] -= (L + .003) / 2

        # Keep red on the left. Allow for its small yaw drift during travel.
        self.green = pg + rg @ [-L/2 - self.green_spacing, -self.green_clearance, 0]
        self.green[2] = pg[2]
        self.yaw = np.arctan2(rg[1, 0], rg[0, 0])
        self.ori = 0.
        self.home = np.array(o["cmd"])
        self.a = self.home[:7].copy()
        self.dest = self.start
        self.H = self.home[7:]
        self.follow = False
        self.motions = self.plan()
        self.ready = True

    def grip(self, other=None):
        """Apply a smaller thumb preload during the red-only interval."""
        load = 0. if other is None else other
        h = self.h.copy()
        h[1] += .0045 * (self.red_load + load) * self.thumb_gain
        h[4:10] += np.tile([.0048, .0036], 3) * np.repeat(
            [self.index_load, self.red_load, load], 2)
        if other is None:
            h[8:10] = self.opened[8:10]
        return h

    def plan(self):
        """Phase, decision count, virtual point, hand target, palm yaw."""
        A, B, C, D = self.start, self.drop, self.green, self.goal
        op = self.opened
        pair = self.grip(self.blue_load)
        single = self.grip()
        new = self.grip(self.green_load)

        def above(p, z):
            return np.array([p[0], p[1], z])

        yield "align",         45, above(A, .136), op,     0
        yield "descend",       32, A,              op,     0
        yield "settle",        12, A,              op,     0
        yield "pinch",         20, A,              pair,   0
        yield "load",           9, A,              pair,   0
        yield "lift",          28, above(A, .100), pair,   0
        yield "first",         77, above(B, .100), pair,   0
        yield "lower",         32, B,              pair,   0
        yield "hover",          7, B,              pair,   0
        yield "release_blue",  16, B,              single, 0
        yield "leave",         27, above(B, .107), single, 0
        yield "replace",       62, above(C, .107), single, self.yaw
        yield "receive",       27, C,              single, self.yaw
        yield "ready",          9, C,              single, self.yaw
        yield "pinch_green",   20, C,              new,    self.yaw
        yield "load_green",     9, C,              new,    self.yaw
        yield "lift_green",    29, above(C, .103), new,    self.yaw
        yield "second",        80, above(D, .103), new,    self.yaw
        yield "lower_both",    35, D,              new,    self.yaw
        yield "hover_both",     8, D,              new,    self.yaw
        yield "release",       16, D,              op,     self.yaw
        yield "clear",         12, D,              op,     self.yaw
        yield "retreat",       42, above(D, .151), op,     self.yaw
        while True:
            yield "done",      60, above(D, .151), op,     self.yaw

    def next_phase(self):
        self.P0, self.H0, self.ang0 = self.dest, self.H, self.ori
        self.phase, self.duration, self.dest, self.H, self.ori = next(self.motions)
        if self.phase == "align":
            self.approach = self.kin.ik(self.dest - self.C, self.R, self.a)
        if self.phase == "load":
            self.follow = True
        if self.phase == "release":
            self.follow = False
            self.H0 = self.H0.copy()
            self.H0[4] += self.acc

    def step(self, o):
        if not self.ready:
            if o.get("geometry") is None:
                return np.array(o["cmd"]), "observe"
            self.begin(o)
        if self.n == 0:
            self.next_phase()

        # Advance only one sample per call even if a callback was delayed.
        self.n += 1
        a = ease(self.n / self.duration)
        p = self.P0 + (self.dest - self.P0) * a
        h = self.H0 + (self.H - self.H0) * a
        z = rz(self.ang0 + (self.ori - self.ang0) * a)
        if self.phase == "align":
            self.a = self.home[:7] + a * (self.approach - self.home[:7])
        else:
            self.a = self.kin.ik(p - z @ self.C, z @ self.R, self.a)

        if self.follow:
            # Keep slight index flexor deflection as the red block yaws.
            # Limit both the update per sample and total correction.
            delta = h[4] + self.acc - o["q"][11]
            self.acc += np.clip(.35 * (.004 * self.index_load - delta), -.002, .002)
            self.acc = min(.14, max(-.06, self.acc))
            h[4] += self.acc

        if self.n >= self.duration:
            self.n = 0
        return np.concatenate([self.a, h]), self.phase
