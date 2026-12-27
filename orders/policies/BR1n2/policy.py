"""Single-order controller. All motion is generated from step observations.

Observe -> register -> approach -> pinch -> lift -> carry -> release -> retract.
After red, gate the next pick on first. A failed pick returns to registration.
"""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from calibrated import CHAIN, ROT, OFFSET, OPEN, TOUCH, HOLD
from locate import locate, rz

RAISE = np.array([0., 0., .105])
# Axial and vertical grasp offsets relative to the drawing's origin.
# Balance load moment against clearance at the shoulder of the scoop.
GRASPS = ((.024, .0045), (.028, .003), (.021, .004))
PUSH = np.array([1.68, -.14, .28, 0., .18, .3, .18, .3, .18, .3, .18, .3])


class Arm:
    """Damped Cartesian continuation on the calibrated seven-axis chain."""
    def __init__(self):
        self.m = mj.MjModel.from_xml_string(CHAIN)
        self.d = mj.MjData(self.m)
        self.J = np.empty((6,7))
        self.lo, self.hi = self.m.jnt_range.T

    def solve(self, p, R, seed):
        m, d, J = self.m, self.d, self.J
        q = d.qpos
        q[:] = seed
        e = np.empty(6)
        for _ in range(35):
            mj.mj_kinematics(m,d)
            e[:3] = p-d.xpos[-1]
            e[3:] = Rotation.from_matrix(R@d.xmat[-1].reshape(3,3).T).as_rotvec()
            if e@e < 1e-15:
                return q.copy()
            mj.mj_comPos(m,d)
            mj.mj_jacBody(m,d,J[:3],J[3:],m.nbody-1)
            dq = J.T @ np.linalg.solve(J@J.T+1e-6*np.eye(6),e)
            q[:] = np.clip(q+dq/max(1.,np.max(abs(dq))/.22), self.lo+.03,self.hi-.03)
        raise ValueError('out of reach')


def ease(n):
    for j in range(1,n+1):
        t = j/n
        yield t*t*(3-2*t)


class Policy:
    streams = ('clouds',)

    def __init__(self):
        self.arm = Arm()
        self.program = self.run()
        self.finished = False

    def step(self, o):
        self.obs = o
        if not self.finished and o['t'] < 98.5:
            try:
                phase = next(self.program)
                return self.q.copy(), phase
            except StopIteration:
                self.finished = True
            except (ValueError, np.linalg.LinAlgError) as exc:
                print('Motion stopped:', str(exc), flush=True)
                self.finished = True
        return np.asarray(o['cmd']).copy(), 'done'

    def pause(self, n, name):
        for _ in range(n):
            yield self.color+'-'+name

    def joint(self, target, n, name):
        start = self.q
        # Peak slope of ease is 1.5. Keep margin to the device's per-tick
        # limits even when returning home after a miss.
        n = max(n, int(np.max(abs(target[:7]-start[:7]))*52)+1,
                int(np.max(abs(target[7:]-start[7:]))*24)+1)
        for a in ease(n):
            self.q = start + a*(target-start)
            yield self.color+'-'+name

    def line(self, target, n, name):
        start = self.point
        for a in ease(n):
            self.point = start + a*(target-start)
            self.q[:7] = self.arm.solve(self.point, self.R, self.q[:7])
            yield self.color+'-'+name

    def missed_pick(self):
        # Under preload a loaded pinch deflects the opposing joints. Require
        # corroborating visual evidence of a low tool before abandoning it.
        deflection = HOLD - np.asarray(self.obs['q'])[7:]
        loaded = deflection[1] > .006 and max(deflection[6],deflection[8]) > .005
        points = self.obs['clouds'][self.color]
        return not loaded and len(points)>100 and np.percentile(points[:,2],90)<.076

    def transfer(self, pose, grasp):
        center, theta = pose
        U = rz(theta)
        self.R = U @ ROT
        # Approach in the scoop's own frame, with thumb on the -y side.
        reach, height = grasp
        pick = center + U@([reach,0,height]-OFFSET)
        dest = self.bins[self.color]
        place = np.array([*dest[:2],dest[4]+.036]) + U@([reach-.004,0.,0.]-OFFSET)
        self.point = pick+RAISE
        seed = np.array([-.1,.1,-.12,1.,.12,1.,-2.-theta])
        initial = self.arm.solve(self.point,self.R,seed)
        yield from self.joint(np.r_[initial,OPEN],75,'approach')
        yield from self.pause(10,'align')
        yield from self.line(pick,66,'descend')
        yield from self.pause(8,'seat')
        yield from self.joint(np.r_[self.q[:7],TOUCH],16,'close')
        yield from self.joint(np.r_[self.q[:7],HOLD],15,'preload')
        yield from self.line(pick+RAISE,52,'lift')
        if self.missed_pick():
            yield from self.joint(np.r_[self.q[:7],OPEN],10,'unloaded')
            yield from self.joint(self.home,75,'reset')
            yield from self.pause(18,'observe')
            return False
        yield from self.line(place+[0.,0.,.085],92,'carry')
        yield from self.line(place,46,'lower')
        yield from self.pause(5,'steady')
        yield from self.joint(np.r_[self.q[:7],OPEN],10,'release')
        yield from self.line(place+RAISE,54,'withdraw')
        yield from self.pause(10,'inspect')
        return True

    def seen_in_bin(self, color, name):
        p = self.obs['clouds'][color]
        dest = self.bins[name]
        if len(p)<80:
            return False
        extent = np.percentile(np.abs(p[:,:2]-dest[:2]),99,axis=0)
        return (extent < np.array(dest[2:4])/2+.002).all() and np.median(p[:,2]) < dest[4]+.040

    def make_room(self, order):
        """For closely spaced separate lanes, slide green into the freed space."""
        tray = self.bins['source']
        poses = [locate(self.obs['clouds'][k],order['drawings'][order['colors'].index(k)],tray)
                 for k in ('green','blue')]
        if any(pose is None for pose in poses):
            return
        (green, ga), (blue, ba) = poses
        # Only push with the two handles pointing away from each other
        # along x, with room for the vertical thumb over the blue handle.
        if not (np.cos(ga)>.995 and np.cos(ba)<-.995 and
                .070 < green[1]-blue[1] < .092 and
                green[1]+.086 < tray[1]+tray[3]/2 and abs(green[0]-blue[0])<.006):
            return
        self.R = np.array([[-1.,0.,0.],[0.,0.,-1.],[0.,-1.,0.]])
        # The extended thumb has its leading face 36 mm in front of the
        # palm reference and its lowest point 143 mm below it.
        start = green + [-.016,-.067,.141]
        self.point = start+RAISE
        initial = self.arm.solve(self.point,self.R,self.home[:7])
        yield from self.joint(np.r_[initial,PUSH],75,'space-approach')
        yield from self.line(start,66,'space-descend')
        yield from self.line(start+[0.,.041,0.],65,'space-slide')
        yield from self.line(start+[0.,.033,0.],18,'space-back')
        yield from self.line(start+[0.,.033,.105],55,'space-lift')
        yield from self.joint(self.home,75,'space-view')
        yield from self.pause(15,'observe')

    def run(self):
        self.q = np.array(self.obs['cmd'],dtype=float)
        self.home = self.q.copy()
        order = self.obs['order']
        self.bins = order['bins']
        for self.color in ('red','blue'):
            drawing = order['drawings'][order['colors'].index(self.color)]
            if self.color=='blue':
                yield from self.make_room(order)
            for grasp in GRASPS:
                for _ in range(45):
                    if self.obs['stamp'] >= 0:
                        pose = locate(self.obs['clouds'][self.color],drawing,self.bins['source'])
                        if pose is not None:
                            break
                    yield self.color+'-observe'
                else:
                    return
                released = yield from self.transfer(pose,grasp)
                if not released:
                    continue
                if self.color=='red':
                    for _ in range(45):
                        if self.obs['events'].get('first'):
                            break
                        yield 'red-confirm'
                    if self.obs['events'].get('first'):
                        break
                elif self.seen_in_bin('blue','blue'):
                    break
            else:
                return
        yield from self.pause(18,'settle')
        # The business signal covers red only. Check the other visible
        # footprints after withdrawal, allowing extra time for settling.
        for _ in range(30):
            if self.seen_in_bin('green','source') and self.seen_in_bin('blue','blue'):
                break
            yield 'verify'
