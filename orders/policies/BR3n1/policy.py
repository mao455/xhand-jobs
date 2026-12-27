"""B, pick by colour with a calibrated three-point pinch.

Observe -> locate -> approach -> grasp -> lift and check -> carry -> level
and release -> retract -> confirm.  A miss returns to locate at safe height.
Only a confirmed first delivery enables blue. Distances in m, angles in rad.
"""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from robot import DOWN, PALM, Robot, rx, ry, rz, template


class Arm(Robot):
    """Keep the public robot's calibrated kinematic chain, omit collision meshes."""

    def __init__(self):
        root = ET.fromstring(template())
        root.remove(root.find("asset"))
        for body in root.findall(".//body"):
            for geom in body.findall("geom"):
                body.remove(geom)
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self.idx = self.m.body(PALM).id
        self.lo, self.hi = self.m.jnt_range.T
        self.j = np.empty((6, 19))


# In a frame with x along the handle, y from thumb to middle/ring.
# Offline support point fit against a 24 mm square handle (clearance.py).
TILT = rx(-.35548636) @ DOWN
OFFSET = np.array([.006, .07726165829, -.13458787619])
TOUCH = np.array([1.58001016, .74778917, .24995982, 0., .20, .31,
                  1.11722168, .29426938, 1.06943608, .336498, .20, .31])
# Change in position commands for 1 N per digit, from J^T n / kp.
PER_N = np.array([.00059101, .00490544, .00371364, 0., 0., 0.,
                  .00503656, .00334330, .00502247, .00335274, 0., 0.])
PRE = TOUCH - PER_N * np.repeat([3., 3.5], [6, 6])
GRIP = TOUCH + PER_N * np.repeat([5., 2.5], [6, 6])
GRASP = .018
ABOVE = .154
STEP = np.repeat([.027, .045], [7, 12])


def identify(o):
    """Use colour votes on visible handle-bearing instances, then track their IDs."""
    if o.get("geometry") is None or o.get("mask") is None or o.get("rgb") is None:
        return None
    parts = [g for g in o["geometry"] if any(
        .035 < b["half"][0] < .041 and np.allclose(b["half"][1:], .012)
        for b in g["boxes"])]
    if len(parts) != 3:
        return None
    votes = {}
    for g in parts:
        pixels = o["rgb"][o["mask"] == g["id"]]
        if len(pixels):
            mean = pixels.mean(axis=0)
            if np.ptp(mean) > 25:
                color = ("red", "green", "blue")[mean.argmax()]
                if color in votes:
                    return None
                votes[color] = g["id"]
    if len(votes) == 2:
        unseen = next(c for c in o["order"]["colors"] if c not in votes)
        votes[unseen] = next(g["id"] for g in parts if g["id"] not in votes.values())
    return votes if len(votes) == 3 else None


def bounds(drawing, p, R):
    """Exact world-axis limits for the union of the drawing's aligned boxes."""
    centers, half = drawing
    points = p + centers @ R.T
    extent = half @ np.abs(R.T)
    return (points - extent).min(axis=0), (points + extent).max(axis=0)


def smooth(n):
    for i in range(1, n + 1):
        x = i / n
        yield x * x * (3 - 2 * x)


class Policy:
    streams = ("geometry", "mask", "rgb")

    def __init__(self):
        self.arm = Arm()
        self.it = None

    def step(self, o):
        self.o = o
        if self.it is None:
            self.q = np.array(o["cmd"], dtype=float)
            self.it = self.run()
        # Advance by one command, even when the last callback took several ticks.
        phase = next(self.it, "stop")
        return self.q.copy(), phase

    def pose(self, color):
        obj = next(g for g in self.o["geometry"] if g["id"] == self.ids[color])
        return np.asarray(obj["p"]), np.asarray(obj["R"]).reshape(3, 3)

    def in_bin(self, color):
        b = self.bins["source" if color == "green" else color]
        lo, hi = bounds(self.drawings[color], *self.pose(color))
        return (np.all(lo[:2] >= b[:2] - b[2:4] / 2 - .0005)
                and np.all(hi[:2] <= b[:2] + b[2:4] / 2 + .0005)
                and abs(lo[2] - b[4]) < .001)

    def wait(self, n, phase):
        for _ in range(n):
            yield phase

    def joint(self, goal, n, phase):
        start = self.q.copy()
        n = max(n, int(np.ceil(1.5 * np.max(np.abs(goal - start) / STEP))))
        for u in smooth(n):
            self.q = start + u * (goal - start)
            yield phase

    def frame(self, pitch):
        self.pitch = pitch
        T = self.axis @ ry(pitch)
        self.rot = T @ TILT
        self.offset = T @ OFFSET

    def move(self, dest, n, phase, pitch=None):
        """Cartesian path of the grip centre. Warm start IK from the preceding tick."""
        x0, a0 = self.center, self.pitch
        for u in smooth(n):
            self.center = x0 + u * (dest - x0)
            if pitch is not None:
                self.frame(a0 + u * (pitch - a0))
            self.q[:7] = self.arm.ik(self.center - self.offset, self.rot, self.q)
            yield phase

    def held(self, color):
        # Check after settling to allow for the four-tick delay of the geometry.
        p, R = self.pose(color)
        dq = self.q[7:] - np.asarray(self.o["q"])[7:]
        return (np.linalg.norm(p + self.grasp * R[:, 0] - self.center) < .017
                and R[2, 2] > .89 and np.linalg.norm(dq) > .008)

    def approach(self, color, attempt):
        p, R = self.pose(color)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        if yaw < -np.pi / 2:
            yaw += 2 * np.pi
        self.axis = rz(yaw)
        self.frame(0.)
        self.grasp = GRASP + .004 * attempt
        start = p + self.axis[:, 0] * self.grasp
        self.center = np.r_[start[:2], ABOVE]
        seed = self.q.copy()
        seed[6] = -1.8 - yaw
        arm = self.arm.ik(self.center - self.offset, self.rot, seed)
        pos, rot = self.arm.fk(arm)
        if (R[2, 2] < .997 or p[2] < .017 or
                np.linalg.norm(pos + self.offset - self.center) > .0002 or
                np.linalg.norm(rot - self.rot) > .002):
            return False
        yield from self.joint(np.r_[arm, PRE], 60, color + " approach")
        yield from self.move(start, 60, color + " descend")
        yield from self.wait(12, color + " settle")
        yield from self.joint(np.r_[self.q[:7], TOUCH], 14, color + " touch")
        yield from self.joint(np.r_[self.q[:7], GRIP], 12, color + " squeeze")
        yield from self.wait(8, color + " balance")
        yield from self.move(start + [0, 0, .082], 48, color + " lift")
        yield from self.wait(11, color + " check")
        return True

    def transport(self, color):
        target = self.bins[color]
        p, _ = self.pose(color)
        dest = self.center.copy()
        dest[:2] += target[:2] - p[:2]
        yield from self.move(dest, 104, color + " carry")
        yield from self.wait(12, color + " align")
        if not self.held(color):
            return
        # The scoop sags toward its blade. Rotate around the actual grip centre,
        # and choose the release height from the lowest predicted corner.
        p, R = self.pose(color)
        correction = np.clip(np.arctan2(R[2, 0], R[2, 2]) + .02, -.12, .22)
        turn = self.axis @ ry(correction) @ self.axis.T
        rel = turn @ (p - self.center)
        low, _ = bounds(self.drawings[color], rel, turn @ R)
        goal = np.r_[target[:2] - rel[:2], max(.023, target[4] + .005 - low[2])]
        yield from self.move(goal, 48, color + " lower", correction)
        yield from self.wait(10, color + " pause")

    def retract(self, color):
        yield from self.joint(np.r_[self.q[:7], PRE], 14, color + " release")
        yield from self.wait(12, color + " clear")
        yield from self.move(np.r_[self.center[:2], ABOVE], 55, color + " withdraw", 0.)

    def run(self):
        for _ in range(120):
            self.ids = identify(self.o)
            if self.ids is not None:
                break
            yield "observe"
        else:
            return
        order = self.o["order"]
        self.bins = {k: np.asarray(b) for k, b in order["bins"].items()}
        self.drawings = {}
        for color, boxes in zip(order["colors"], order["drawings"]):
            a = np.asarray(boxes)
            self.drawings[color] = (a[:, 0, :], a[:, 1, :] / 2)

        for color in ("red", "blue"):
            for attempt in range(3):
                if not (yield from self.approach(color, attempt)):
                    return
                if self.held(color):
                    yield from self.transport(color)
                yield from self.retract(color)
                yield from self.wait(12, color + " verify")
                if self.in_bin(color):
                    if color == "red":
                        for _ in range(90):
                            if self.o["events"]["first"]:
                                break
                            yield "confirm"
                        else:
                            return
                    break
            else:
                return

        # The business event confirms red. Allow all bodies time to settle
        # without hand contact before requesting the final evaluation.
        count = 0
        for _ in range(150):
            if all(self.in_bin(c) for c in self.ids):
                count += 1
                if count >= 40:
                    while True:
                        yield "done"
            else:
                count = 0
            yield "settle"
