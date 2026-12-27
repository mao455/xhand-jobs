"""J3. Localize -> remove -> recycle -> pick -> seat -> turn -> retract.

Missed lift over the original support -> remeasure and regrasp once.
Loss in transit or infeasible motion -> hold and request stop.
All trajectories are generated for the order in the current episode.
"""
import numpy as np
from geometry import planes
from locate import locate, stationary_pose
from robot import Robot, rz

HZ = 60
# Pitches reduce height imbalance between thumb and opposing contact points.
PITCH = {36: -.060, 40: -.120, 44: -.166}
PRELOAD = 6.0  # N per side, nominal elastic preload, no force sensor
LOCK_MARGIN = .065  # rad short of the nominal lock, to stay off the stop
RATE = np.array([3.] * 7 + [5.] * 12) / HZ


class Policy:
    version = "J3-v6"

    def __init__(self):
        self.r = Robot()
        self.pick = None
        self.estimates = []
        self.last_stamp = -1
        self.retried = set()
        self.path = []
        self.index = self.k = 0
        self.abort = False

    def scan(self, obs):
        if obs["stamp"] > self.last_stamp:
            self.last_stamp = obs["stamp"]
            fit = locate(obs["clouds"]["cyan"], obs["order"])
            if fit is not None:
                self.estimates.append(np.r_[fit[0], fit[1]])
        if len(self.estimates) >= 3 or (obs["t"] > .8 and self.estimates):
            est = np.median(self.estimates, axis=0)
            self.pick = est[:2], est[2]

    @staticmethod
    def waypoint(name, seconds, pose, hand):
        return name, round(seconds * HZ), pose, hand

    def setup(self, order, initial=None):
        self.order = order
        width = order["cap_size"][1]
        self.R, offset, self.pre, self.touch, dq = planes(
            self.r, width, pitch=PITCH[round(1000 * width)])
        self.hold = self.touch + PRELOAD * dq
        # Payload reference is the bottom center, not the palm.
        self.u = offset - np.array([0., 0., order["cap_center_height"]])
        self.initial = self.r.home() if initial is None else np.array(initial, dtype=float)
        self.arm = self.initial[:7].copy()
        lock, entry = order["lock"], order["entry"]
        goal = lock - LOCK_MARGIN
        xy, heading = self.pick

        def socket(a, z=0.):
            return np.r_[order["socket"], a] + [0., 0., z, 0.]

        def tray(z):
            return np.r_[order["recycle"], entry] + [0., 0., z, 0.]

        def rack(z):
            return np.array([*xy, order["rack"][2] + z, heading])

        self.pose = socket(lock, .092)
        self.g = self.pre
        self.first = np.r_[self.ik(self.pose), self.pre]

        def add(name, seconds, pose, hand=None):
            self.path.append(self.waypoint(name, seconds, pose, self.hold if hand is None else hand))

        # Clearance inside the bayonet is 4 mm. Float before rotating.
        add("old_approach", 1.75, self.pose, self.pre)
        add("old_lower", .94, socket(lock), self.pre)
        add("old_approach_grip", .46, socket(lock), self.touch)
        add("old_grip", .25, socket(lock))
        add("old_float", .25, socket(lock, .002))
        add("old_turn", 2.8, socket(entry, .002))
        add("old_lift", .90, socket(entry, .075))
        add("old_transfer", 1.80, tray(.081))
        add("old_lower_tray", 1., tray(.002))
        add("old_unload", .20, tray(.002), self.touch)
        add("old_open", .48, tray(.002), self.pre)
        add("old_exit", 1., tray(.106), self.pre)

        add("new_cross", 2.45, rack(.102), self.pre)
        add("new_lower", 1.10, rack(0.), self.pre)
        add("new_approach_grip", .46, rack(0.), self.touch)
        add("new_grip", .25, rack(0.))
        add("new_lift", .85, rack(.068))
        add("new_transfer", 2.05, socket(entry, .072))
        add("new_insert", 1., socket(entry, .0016))
        add("new_turn", 2.80, socket(goal, .0016))
        add("new_unload", .20, socket(goal, .0016), self.touch)
        add("new_open", .48, socket(goal, .0016), self.pre)
        add("new_exit", 1., socket(goal, .111), self.pre)

    def ik(self, pose):
        spin = rz(pose[3])
        self.arm = self.r.ik(pose[:3] - spin @ self.u, spin @ self.R, self.arm)
        return self.arm

    def retry(self, obs, old, cloud):
        if old in self.retried or obs["t"] > 43:
            return False
        src = stationary_pose(cloud, self.order, old)
        if src is None:
            return False
        self.retried.add(old)
        again = []

        def add(name, seconds, pose, hand):
            label = ("old_" if old else "new_") + "retry_" + name
            again.append(self.waypoint(label, seconds, pose, hand))

        add("clear", .5, self.pose, self.pre)
        add("align", 1.8, src + [0, 0, .075, 0], self.pre)
        add("lower", 1., src, self.pre)
        add("approach", .55, src, self.touch)
        add("grip", .32, src, self.hold)
        if old:
            add("float", .3, src + [0, 0, .002, 0], self.hold)
            src = np.r_[self.order["socket"], self.order["entry"]]
            add("unlock", 2.8, src + [0, 0, .002, 0], self.hold)
        add("lift", 1.15, src + [0, 0, .075, 0], self.hold)
        self.path[self.index:self.index] = again
        return True

    def check_payload(self, obs, name):
        """Check at the ends of lifts and transfers, before the next motion."""
        old = name.startswith("old")
        cloud = obs["clouds"]["orange" if old else "cyan"]
        deflection = np.asarray(obs["cmd"]) - obs["q"]
        pressure = deflection[8] + deflection[13] + deflection[15]
        # Typical sum in contact is about 0.04 rad. Treat missing vision alone
        # as inconclusive. A carried cap should extend above 0.17 m.
        if pressure >= .009 or len(cloud) < 80 or np.percentile(cloud[:, 2], 98) > .148:
            return True
        return name.endswith("transfer") and self.retry(obs, old, cloud)

    def step(self, o):
        cmd = np.asarray(o["cmd"])
        if self.abort:
            return cmd, "stop"
        if self.pick is None:
            self.scan(o)
            if self.pick is None:
                return cmd, "locate" if o["t"] < 2. else "stop"
        if not self.path:
            self.setup(o["order"], o["q"])
        if self.index == len(self.path):
            return self.final, "done"
        if self.k == 0:
            name = self.path[self.index][0]
            if name in ("old_transfer", "old_lower_tray", "new_transfer", "new_insert"):
                if not self.check_payload(o, name):
                    self.abort = True
                    return cmd, "stop"
            self.p0, self.g0 = self.pose, self.g

        name, duration, p, g = self.path[self.index]
        self.k += 1
        s = self.k / duration
        w = s * s * (3 - 2 * s)
        self.pose = self.p0 + w * (p - self.p0)
        self.g = self.g0 + w * (g - self.g0)
        if self.index == 0:
            q = self.initial + w * (self.first - self.initial)
        else:
            q = np.r_[self.ik(self.pose), self.g]
        # Do not continue a clipped IK jump into a different arm branch.
        if not np.isfinite(q).all() or np.any(abs(q - cmd) > RATE + 1e-6):
            self.abort = True
            return cmd, "stop"
        if self.k >= duration:
            self.k = 0
            self.index += 1
            self.final = q
        return q, name
