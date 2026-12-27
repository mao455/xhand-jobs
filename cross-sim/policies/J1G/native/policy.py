"""J1 top pinch. All coordinates and commands are in SI units.

Observe -> approach -> close -> check grip -> lift -> check lift ->
carry -> wait for scan (one lower pass if needed) -> return -> align ->
insert -> release -> withdraw -> verify -> done.
Empty grasp, loss in transit, missing event or a loose return can re-enter
observe. Each cycle has its own observations, event and attempt budget.
"""
import numpy as np
from robot import Robot, rz
from geometry import planes

UP = np.array([0., 0., 1.])
LIFT = .109
DEPTH = .025
RELEASE = .004
WIDTH_BIAS = -.00035
VERSION = "J1-v2"


def sense(points, rack):
    """Fit the broad faces above the neighbors. Return dx,dy,width,top,yaw."""
    # Work in millimeters. Use the upper rim for x to exclude the optional rib.
    x, y, z = (points * 1000).T.astype(float)
    x -= rack[0] * 1000
    y -= rack[1] * 1000
    sel = (abs(x) < 59) & (abs(y) < 38) & (z > 88) & (z < 164)
    if sel.sum() < 80:
        return None
    h = np.quantile(z[sel], .935)
    if h < 144:
        return None
    top = z[sel & (abs(z - h) < 2)]
    h = np.clip(np.median(top) if len(top) else h, 148, 158)
    edge = x[sel & (z > h - 25)]
    if len(edge) < 30:
        return None
    ends = np.quantile(edge, [.01, .99])
    if not 63 < ends[1] - ends[0] < 93:
        return None
    cx = np.mean(ends)
    side = sel & (abs(x - cx) < 29) & (z < h - 4)
    # Separate sides by the largest part of the empty band between them.
    ym, yp = np.quantile(y[side], [.1, .9]) if side.any() else (0, 0)
    half = (ym + yp) / 2
    side &= abs(y - half) > 8
    low = side & (y < half)
    high = side & (y > half)
    if min(low.sum(), high.sum()) < 30:
        return None
    ym, yp = np.median(y[low]), np.median(y[high])
    w, cy = yp - ym, (yp + ym) / 2
    if not 32 < w < 43:
        return None
    # Shared yaw of the two faces, with outlier rejection.
    xx = x[side] - cx
    e = y[side] - cy - .5 * w * np.sign(y[side] - cy)
    slope = 0.
    for _ in range(2):
        good = abs(e - xx * slope) < 2.5
        slope = (e[good] @ xx[good]) / (xx[good] @ xx[good] + 1.)
    yaw = np.arctan(slope)
    return np.array([cx * .001, cy * .001, w * .001, h * .001, yaw])


class Grip:
    """Match three fingertip supports and balance their virtual spring loads."""
    def __init__(self, robot, width, force):
        gap = width + WIDTH_BIAS
        # Match the z heights of the three contacts as a function of thickness.
        pitch = -.09 - 8 * (gap - .038)
        self.R, self.off, self.pre, self.touch, dq = planes(robot, gap, pitch=pitch)
        self.closed = self.touch + force * dq


class Policy:
    chain_memory = True

    def __init__(self):
        self.robot = Robot()
        self.cycle = 0
        self.anchor = None

    def step(self, o):
        self.obs = o
        if self.cycle != o["cycle"]:
            self.cycle = o["cycle"]
            if self.cycle == 1:
                self.anchor = None
            order = o["order"]
            self.primary = order["primary"]
            self.rack = np.array(order["rack"], float)
            self.station = np.array(order["station"], float)
            self.q = np.array(o["cmd"], float)
            self.sequence = self._cycle()
        phase = next(self.sequence)
        return self.q.copy(), phase

    def _log(self, *args):
        print(VERSION, self.cycle, round(self.obs["t"], 3), *args, flush=True)

    @property
    def points(self):
        return self.obs["clouds"][self.primary]

    @property
    def scanned(self):
        return bool(self.obs["events"]["scanned"])

    def _observe(self, phase):
        # Reject frames exposed before the hand cleared the object.
        begin = self.obs["t"]
        stamp = -1.
        samples = []
        while self.obs["t"] - begin < .65:
            if self.obs["stamp"] >= begin and self.obs["stamp"] > stamp:
                stamp = self.obs["stamp"]
                p = self.points
                if len(p) > 80:
                    # Normally the book is in the rack. A failed transfer can
                    # leave it upright over the scan mat.
                    mat = np.median(p[::5, 1]) > 0
                    ref = self.station if mat else self.rack
                    estimate = sense(p, ref)
                    if estimate is not None:
                        estimate[:2] += ref
                        samples.append(estimate)
                        if len(samples) == 5:
                            break
            yield phase
        if not samples:
            self._log(phase, "no fit")
            return None
        pose = np.median(samples, axis=0)
        self._log(phase, len(samples), "mm,mrad", np.round(1000 * pose, 2))
        return pose

    def _ik(self, pos, yaw, seed):
        R = rz(yaw)
        return self.robot.ik(pos - R @ self.g.off, R @ self.g.R, seed)

    def _loaded(self):
        # Use only at constant finger targets. Free-joint tracking error then
        # decays, while normal load deflects thumb and opposing fingers.
        d = np.subtract(self.obs["cmd"], self.obs["q"])
        return d[8] > .004 and d[13] + d[15] > .006

    def _move(self, phase, ticks, to, hand=None, yaw=None, first=False, watch=False):
        a = self.q.copy()
        if first:
            self.pos, self.yaw = to, yaw
            goal = self._ik(to, yaw, a)
            # The joint-space approach starts with the measured current command.
            ticks = max(ticks, int(np.ceil(max(abs(goal - a[:7])) * 42)))
        pos0, yaw0 = self.pos, self.yaw
        if yaw is None:
            yaw = yaw0
        for i in range(1, ticks + 1):
            t = i / ticks
            f = t**3 * (10 + t * (-15 + 6*t))
            self.pos = pos0 + (to - pos0) * f
            self.yaw = yaw0 + (yaw - yaw0) * f
            if first:
                self.q[:7] = a[:7] + (goal - a[:7]) * f
            elif to is not pos0 or yaw != yaw0:
                self.q[:7] = self._ik(self.pos, self.yaw, self.q)
            if hand is not None:
                self.q[7:] = a[7:] + (hand - a[7:]) * f
            yield phase
            if watch:
                self.unloaded = 0 if self._loaded() else self.unloaded + 1
                if self.unloaded >= 8 and not self._aloft():
                    self._log("lost", phase)
                    return False
        return True

    def _aloft(self):
        p = self.points
        return len(p) >= 80 and np.count_nonzero(p[:, 2] > .185) > 40

    def _air_box(self):
        p = self.points
        if len(p) < 300:
            return None
        lo, hi = np.quantile(p, [.005, .995], axis=0)
        size = hi - lo
        if (.060 < size[0] < .105 and .029 < size[1] < .062 and
                .13 < size[2] < .175 and np.isfinite(lo).all()):
            return (hi[:2] + lo[:2]) * .5, lo[2]
        return None

    def _adjust(self, goal):
        # The lower edge is visible above the rack before insertion. Leave a
        # deadband for optical bias, tracking lag and the optional 3 mm spine.
        box = self._air_box()
        delta = np.zeros(3)
        if box is not None:
            xy, bottom = box
            error = np.r_[self.home[:2] - xy, LIFT - bottom]
            dead = np.array([.002, .0015, .0015])
            delta = np.clip(error - np.clip(error, -dead, dead), -.006, .006)
        self._log("insert correction mm", np.round(delta * 1000, 2))
        if max(abs(delta)) > .00025:
            yield from self._move("center", 21, self.pos + delta)
            return goal + delta
        return goal

    def _read(self, scan):
        # The event is latched by the station and reset between orders.
        for _ in range(47):
            if self.scanned:
                return True
            yield "scan"
        if not self._loaded() and not self._aloft():
            return False
        aim = scan - .035 * UP
        box = self._air_box()
        if box is not None:
            aim[:2] += np.clip(self.station - box[0], -.018, .018)
        self._log("retry read")
        if not (yield from self._move("resight", 45, aim, watch=True)):
            return False
        for _ in range(60):
            if self.scanned:
                break
            yield "scan2"
        return (yield from self._move("lift_back", 45, scan, watch=True))

    def _release(self, goal):
        yield from self._move("relax", 14, self.pos, self.g.touch)
        yield from self._move("open", 25, self.pos, self.g.pre)
        yield from self._move("clear", 54, goal + .098 * UP)

    def _attempt(self, pose, retry):
        x, y, _, _, yaw = pose
        x0, y0, width, h, _ = self.anchor
        z = h - DEPTH - (.002 if retry else 0.)
        self.home = home = np.array([x0, y0, z])
        at = np.array([x, y, z + (.0004 if y > 0 else 0.)])
        scan = np.r_[self.station, z + LIFT]
        self.g = g = Grip(self.robot, width, 6.4 if retry else 5.6)
        self.unloaded = 0
        yield from self._move("approach", 60, at + .098*UP, g.pre, yaw, True)
        yield from self._move("descend", 52, at)
        for _ in range(9):
            yield "align"
        yield from self._move("contact", 29, at, g.touch)
        yield from self._move("grip", 16, at, g.closed)
        for _ in range(4):
            yield "check"
        if not self._loaded():
            self._log("empty pinch")
            yield from self._release(at)
            return
        yield from self._move("lift", 72, at + LIFT*UP)
        for _ in range(7):
            yield "check_lift"
        if not self._loaded() and not self._aloft():
            self._log("empty lift")
            yield from self._move("reopen", 26, self.pos, g.pre)
            return
        if not self.scanned:
            ok = yield from self._move("carry", 99, scan, yaw=0., watch=True)
            if not ok or not (yield from self._read(scan)):
                yield from self._move("reopen", 26, self.pos, g.pre)
                return
        self._log("scanned", self.scanned)
        # Include the yaw correction even in a local re-seat.
        ticks = 99 if np.linalg.norm(home[:2] - self.pos[:2]) > .05 else 38
        if not (yield from self._move("return", ticks, home + LIFT*UP, yaw=0., watch=True)):
            yield from self._move("reopen", 26, self.pos, g.pre)
            return
        for _ in range(9):
            yield "look_down"
        if not self._loaded() and not self._aloft():
            yield from self._move("reopen", 26, self.pos, g.pre)
            return
        seat = yield from self._adjust(home + RELEASE * UP)
        yield from self._move("insert", 72, seat)
        for _ in range(12):
            yield "settle"
        yield from self._release(home)

    def _cycle(self):
        pose = yield from self._observe("observe")
        if pose is None:
            # Move clear of the camera sightlines and reacquire once.
            a = self.q.copy()
            for f in np.linspace(0., 1., 91):
                self.q = a + (self.robot.home() - a) * (3 - 2*f) * f**2
                yield "view"
            pose = yield from self._observe("observe")
        if pose is not None and self.anchor is None:
            self.anchor = pose.copy()
            self.anchor[:2] = self.rack + np.clip(pose[:2] - self.rack, [-.003, -.001], [.003, .001])
            pose[4] = 0.
        for attempt in range(3):
            if pose is None or self.obs["t"] > 29:
                break
            if abs(pose[4]) > .14 or abs(pose[2] - self.anchor[2]) > .002:
                self._log("outside grip envelope")
                break
            yield from self._attempt(pose, attempt > 0)
            pose = yield from self._observe("verify")
            if self.scanned and pose is not None:
                d = pose[:2] - self.anchor[:2]
                if abs(d[0]) < .008 and abs(d[1]) < .006 and abs(pose[4]) < .08:
                    break
        self._log("withdrawn, scan event", self.scanned)
        while True:
            yield "done"
