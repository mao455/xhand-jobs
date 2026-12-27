"""Two-stage bin picking controller. Only uses observations from step()."""

import numpy as np
from motion import Kin, rz

COLORS = ("red", "blue")
UP = np.array([0.0, 0.0, 1.0])


class Block:
    def __init__(self, item):
        self.id = int(item["id"])
        self.p = np.asarray(item["p"], dtype=float)
        self.R = np.asarray(item["R"], dtype=float).reshape(3, 3)
        self.h = np.asarray(item["boxes"][0]["half"], dtype=float)
        self.ext = np.abs(self.R) @ self.h
        self.top = self.p[2] + self.ext[2]
        self.bottom = self.p[2] - self.ext[2]
        self.up = int(np.argmax(abs(self.R[2])))
        self.tilt = np.arccos(min(1, abs(self.R[2, self.up])))

    def fits(self, b):
        return (
            np.all(np.abs(self.p[:2] - b[:2]) + self.ext[:2] <= b[2:4] / 2 + 0.00095)
            and self.bottom >= b[4] - 0.001
        )


def blocks(geometry):
    return {
        int(v["id"]): Block(v)
        for v in geometry
        if len(v["boxes"]) == 1
        and 0.012 < min(v["boxes"][0]["half"])
        and max(v["boxes"][0]["half"]) < 0.021
    }


def ramp(i, n):
    return 0.5 - 0.5 * np.cos(np.pi * i / n)


class Probe:
    origin = np.array([-0.004, 0.1004, -0.1378])
    hand = np.array(
        [1.23, -0.88, 0.05, 0, 0.025, 0.025, 0.98, 0.68, 0.025, 0.025, 0.025, 0.025]
    )


class Policy:
    streams = ("geometry", "mask", "rgb")

    def __init__(self):
        self.arm = Kin()
        self.run = None
        self.color = {}
        self.drags = {}
        self.retry = {}
        self.yaw = 0.0
        self.scene = {}
        self.last_image = -1

    def identify(self, o):
        if len(self.color) == 8 or o["stamp"] == self.last_image or o["mask"] is None:
            return
        self.last_image = o["stamp"]
        mask = np.asarray(o["mask"])
        rgb = np.asarray(o["rgb"])
        for k in self.scene:
            if k in self.color:
                continue
            pix = rgb[mask == k]
            if len(pix) < 4:
                continue
            vote = pix[:, 0].astype(int) - pix[:, 2]
            net = int(np.count_nonzero(vote > 75) - np.count_nonzero(vote < -75))
            if abs(net) >= 4:
                self.color[k] = COLORS[int(net < 0)]
        for i, c in enumerate(COLORS):
            if list(self.color.values()).count(c) == 4:
                for k in self.scene:
                    self.color.setdefault(k, COLORS[1 - i])

    def step(self, o):
        if self.run is None:
            self.bins = {
                key: np.array(b, dtype=float) for key, b in o["order"]["bins"].items()
            }
            self.first = dict(zip(COLORS, o["order"]["first"]))
            self.cmd = np.asarray(o["cmd"]).copy()
            self.run = self.work()
        self.o = o
        if o.get("geometry") is not None and o["stamp"] != self.last_image:
            self.scene = blocks(o["geometry"])
            self.identify(o)
            self.last_image = o["stamp"]
        return next(self.run)

    def wait(self, n, label):
        for _ in range(n):
            yield self.cmd, label

    def joints(self, goal, n, label):
        start = self.cmd
        n = max(
            n,
            int(np.ceil(np.max(abs(goal - start)[:7]) * 42)),
            int(np.ceil(np.max(abs(goal - start)[7:]) * 24)),
        )
        for i in range(1, n + 1):
            self.cmd = start + (goal - start) * ramp(i, n)
            yield self.cmd, label

    def line(self, goal, seconds, label):
        k = self.arm
        start = k.tcp(self.cmd)
        n = round(60 * seconds)
        for i in range(1, n + 1):
            q = k.solve(start + (goal - start) * ramp(i, n), self.cmd)
            a = np.r_[q, self.cmd[7:]]
            parts = max(1, int(np.ceil(np.max(abs(q - self.cmd[:7])) / 0.037)))
            old = self.cmd
            for j in range(1, parts + 1):
                self.cmd = old + (a - old) * (j / parts)
                yield self.cmd, label

    def fingers(self, h, n, label):
        yield from self.joints(np.r_[self.cmd[:7], h], n, label)

    def status(self):
        self.where = {
            k: next((name for name, b in self.bins.items() if v.fits(b)), None)
            for k, v in self.scene.items()
        }
        self.second = bool(self.o["events"].get("first"))
        self.need = {
            c: (4 if self.second else self.first[c])
            - sum(self.color.get(k) == c and w == c for k, w in self.where.items())
            for c in COLORS
        }

    def clearance(self, obj, cloud):
        b = self.bins[self.where[obj.id] or "source"]
        under = cloud[cloud[:, 2] < b[4] + b[5] + 0.002]
        wall = 0.05
        if len(under):
            wall = np.min(b[2:4] / 2 - abs(under[:, :2] - b[:2]))
        gap = 0.05
        for k, v in self.scene.items():
            if k == obj.id or np.max(abs(v.p[:2] - obj.p[:2])) > 0.14:
                continue
            test = cloud[cloud[:, 2] < v.top + 0.002]
            if len(test):
                proj = abs((test - v.p) @ v.R) - v.h
                gap = min(gap, np.min(np.max(proj, axis=1)))
        return wall, gap

    def choices(self):
        # Consider the highest member of a stack first, even if it has
        # to be put back into a free patch of the source tray.
        movable = set()
        covered = set()
        for k, v in self.scene.items():
            if self.where[k] == "source" and self.need.get(self.color.get(k), 1) <= 0:
                continue
            movable.add(k)
        while True:
            prior = len(movable)
            for k in list(movable):
                v = self.scene[k]
                for j, u in self.scene.items():
                    if (
                        u.p[2] > v.p[2] + 0.017
                        and np.linalg.norm(u.p[:2] - v.p[:2]) < 0.040
                    ):
                        movable.add(j)
                        covered.add(k)
            if prior == len(movable):
                break
        for key, v in self.scene.items():
            if key not in movable or key in covered:
                continue
            c = self.color.get(key)
            where = self.where[key]
            if where == c and c and self.need[c] >= 0:
                continue
            for axis in range(3):
                if axis == v.up:
                    continue
                width = round(v.h[axis] * 2, 6)
                g = self.arm.grasp(width)
                for sign in [-1, 1]:
                    y = sign * v.R[:, axis]
                    yaw = float(np.arctan2(-y[0], y[1]))
                    T = rz(yaw)
                    pad = 0.0035 + max(0.0, v.h[v.up] - 0.015)
                    xyz = v.p.copy()
                    xyz[2] = max(0.0035, v.p[2] - v.h[v.up] + pad)
                    cloud = g.cloud @ T.T + xyz
                    wall, gap = self.clearance(v, cloud)
                    score = (
                        min(0.009, wall, gap) * 1000
                        - 4 * max(-wall * 1000, 0)
                        - max(-gap * 1000, 0)
                    )
                    score += (
                        min(0.035, v.bottom - 0.006) * 210
                        - 0.45 * abs(yaw)
                        - 0.35 * abs(yaw - self.yaw)
                    )
                    score -= v.tilt * 30 + max(width * 1000 - 32, 0) * 0.16
                    score -= self.retry.get((key, axis, sign), 0) * 22
                    if not c:
                        score -= 12
                    elif where == "source" and self.need[c] <= 0:
                        score -= 25
                    if where != "source":
                        score += 12
                    yield score, (key, axis, sign), yaw, xyz, g, wall, gap

    def free_direction(self, v):
        # Evaluate short strokes on the top face. Keep room around both
        # endpoints, and prefer moving away from any close neighbour.
        b = self.bins[self.where[v.id] or "source"]
        phi = np.arange(32) * np.pi / 16
        directions = np.column_stack((np.cos(phi), np.sin(phi)))

        def margin(x):
            wall = np.min(b[2:4] / 2 - abs(x - b[:2]), axis=1)
            other = np.full(len(x), 0.100)
            for k, u in self.scene.items():
                if k != v.id:
                    other = np.minimum(other, np.linalg.norm(x - u.p[:2], axis=1))
            return np.minimum(wall, 0.74 * other), wall, other

        mid, mw, mo = margin(v.p[:2] + directions * 0.022)
        end, ew, eo = margin(v.p[:2] + directions * 0.049)
        score = np.minimum(mid, 0.055) + 0.65 * np.minimum(end, 0.064) + 0.3 * end
        score -= (
            3 * np.maximum(0.041 - eo, 0)
            + 3 * np.maximum(0.040 - mo, 0)
            + 3 * np.maximum(0.035 - ew, 0)
        )
        score += 0.001 * np.cos(phi * 3 + self.drags.get(v.id, 0) * 2.1)
        attempt = self.drags.get(v.id, 0)
        if attempt > 2:
            score += 0.028 * np.cos(phi * 2 + attempt * 2.4)
        i = np.argmax(score)
        D = np.r_[directions[i], 0.0]
        length = np.clip(0.050 - max(0, 0.053 - eo[i]), 0.023, 0.050)
        return D, length

    def separate(self, v):
        # Use skin friction to bring a part away from a wall or from
        # another part. Reobserve after the stroke, including after tipping.
        self.drags[v.id] = self.drags.get(v.id, 0) + 1
        D, length = self.free_direction(v)
        self.yaw = float(np.arctan2(-D[0], D[1]))
        b = self.bins[self.where[v.id] or "source"]
        margin = np.min(b[2:4] / 2 - abs(v.p[:2] - b[:2]))
        back = np.clip(margin - 0.012, 0, 0.009)
        pos = v.p - D * back
        pos[2] = v.top
        attempt = self.drags[v.id]
        depth = 0.0011
        if v.tilt > 0.09 and attempt >= 2:
            # A friction stroke across the nominal top can miss a tilted
            # piece completely. Start at its highest edge and topple it.
            z = v.R[2]
            edge = v.p + v.R @ (np.sign(z) * v.h * (abs(z) > 0.04))
            span = b[2:4] / 2 - 0.012
            pos[:2] = b[:2] + np.clip(edge[:2] - 0.002 * D[:2] - b[:2], -span, span)
            depth = 0.0016 + min(0.0014, 0.00045 * (attempt - 2))
        elif attempt >= 3:
            pos = v.p - D * back * (0.4 if attempt % 2 else 0.9)
            pos[2] = v.top
            depth = 0.00135
        goal = pos - depth * UP
        end = goal + D * length
        k = self.arm
        k.orient(Probe, self.yaw)
        q = k.solve(pos + 0.098 * UP, k.home())
        yield from self.joints(np.r_[q, Probe.hand], 56, "separate_" + str(v.id))
        yield from self.wait(5, "align_probe")
        yield from self.line(pos + 0.012 * UP, 0.69, "aim")
        yield from self.line(goal, 0.36, "contact")
        yield from self.line(end, 0.82, "slide")
        yield from self.line(end + 0.016 * UP, 0.25, "unload")
        yield from self.line(end + 0.102 * UP, 0.66, "raise")
        yield from self.wait(12, "inspect")

    def reserve(self):
        b = self.bins["source"]
        grid = np.mgrid[-0.085:0.086:0.01, -0.065:0.066:0.01].reshape(2, -1).T + b[:2]
        wall = np.min(b[2:4] / 2 - abs(grid - b[:2]), axis=1)
        free = np.min(
            [np.linalg.norm(grid - u.p[:2], axis=1) for u in self.scene.values()],
            axis=0,
        )
        return np.r_[
            grid[np.argmax(np.minimum(free, wall + 0.016) + 0.2 * free)], 0.067
        ]

    def destination(self, c, p):
        b = self.bins[c]
        slots = [b[:2] + [dx, dy] for dx in (-0.040, 0.040) for dy in (-0.035, 0.035)]

        def rank(x):
            sep = min(
                [0.065] + [np.linalg.norm(x - v.p[:2]) for v in self.scene.values()]
            )
            return sep - 0.03 * np.linalg.norm(p[:2] - x)

        return np.r_[max(slots, key=rank), 0.054]

    def work(self):
        while len(self.scene) != 8:
            yield self.cmd, "observe"
        while True:
            self.status()
            picks = sorted(self.choices(), key=lambda x: -x[0])
            if not picks:
                yield from self.wait(6, "done" if self.second else "first_wait")
                continue
            score, tag, yaw, xyz, g, wall, gap = picks[0]
            obj = self.scene[tag[0]]
            if wall < -0.002 or gap < -0.0015 or obj.tilt > 0.09:
                yield from self.separate(obj)
                continue
            self.retry[tag] = self.retry.get(tag, 0) + 1
            key = tag[0]
            self.yaw = yaw
            k = self.arm
            k.orient(g, yaw)
            before = xyz.copy()
            before[2] = 0.149
            q = k.solve(before, k.home())
            label = str(key) + "_" + self.color.get(key, "?") + "_" + str(round(score))
            yield from self.joints(np.r_[q, g.spread], 54, "reach_" + label)
            yield from self.wait(5, "align")
            yield from self.line(xyz, 1.0, "down")
            yield from self.wait(9, "settle")
            yield from self.fingers(g.hold, 15, "grip")
            yield from self.wait(6, "preload")
            yield from self.line(before, 0.88, "lift")
            yield from self.wait(6, "check")
            v = self.scene[key]
            if np.linalg.norm(v.p - before) > 0.046:
                yield from self.fingers(g.spread, 10, "miss")
                continue
            c = self.color.get(key)
            if c and self.need[c] > 0:
                target = self.destination(c, xyz)
            else:
                target = self.reserve()
            high = target.copy()
            high[2] = 0.149
            yield from self.line(
                high, max(1.15, np.linalg.norm(high - before) * 4.8), "carry_" + str(c)
            )
            yield from self.line(target, 0.67, "lower")
            yield from self.wait(7, "balance")
            yield from self.fingers(g.spread, 12, "release")
            yield from self.wait(5, "clear")
            yield from self.line(high, 0.61, "withdraw")
            yield from self.wait(8, "survey")
