"""Closed-loop red then blue delivery with a three-finger handle grasp."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np


BASE = Path(__file__).resolve().parent / 'bundle'


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def surface(o, color):
    """Return visible world points and horizontal normals of one painted body."""
    rgb = o['rgb']
    channel = {'red': 0, 'blue': 2, 'green': 1}[color]
    marked = rgb[..., channel].astype(np.int16) - rgb[..., (channel + 1) % 3] > 60
    labels, counts = np.unique(o['mask'][marked], return_counts=True)
    if not counts.size or counts.max() < 100:
        return None
    mask = o['mask'] == labels[counts.argmax()]
    cal = o['calib']
    points, normals = [], []
    for i in range(2):
        v, u = np.nonzero(mask[i])
        rays = np.stack([(u - cal['cx']) / cal['fx'], (v - cal['cy']) / cal['fy'],
                         np.ones(len(u))], axis=1)
        p = (rays @ cal['R_world_to_camera'][i]) * o['ideal'][i, v, u, None]
        p += cal['eyes_m'][i]
        points.append(p)

        # Only form triangles between three pixels of this same instance.
        grid = np.empty((*mask.shape[1:], 3))
        grid[v, u] = p
        a, b = np.nonzero(mask[i, :-1, :-1] & mask[i, 1:, :-1] & mask[i, :-1, 1:])
        h = grid[a, b]
        n = np.cross(grid[a + 1, b] - h, grid[a, b + 1] - h)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-14)
        normals.append(n[abs(n[:, 2]) < .01, :2])
    return np.concatenate(points), np.concatenate(normals)


def locate(o, color):
    """Estimate an upright scoop frame, with local +x toward the handle."""
    observed = surface(o, color)
    if observed is None or len(observed[1]) < 15:
        return None
    p, normals = observed
    x, y = normals.T
    # Side walls and end faces define the same axes modulo 90 degrees.
    fourth = (x + 1j*y)**4
    angle = np.angle(np.mean(fourth)) / 4
    angle += np.median(np.angle(fourth * np.exp(-4j*angle))) / 4
    q = p @ yaw(angle)
    if np.ptp(q[:, 1]) > np.ptp(q[:, 0]):
        angle += np.pi/2
        q = p @ yaw(angle)
    lo, hi = q.min(axis=0), q.max(axis=0)
    mid = (lo + hi) / 2
    # The width outside the square handle only occurs at the scoop end.
    head = q[abs(q[:, 1] - mid[1]) > .016, 0]
    if len(head) < 10:
        return None
    center = yaw(angle) @ mid
    if np.median(head) > mid[0]:
        angle += np.pi
    center[2] = hi[2] - .012
    return center, angle


def pick_pose(o, color):
    """Require an upright part in the source, including after a missed lift."""
    pose = locate(o, color)
    if pose is None:
        return None
    p, angle = pose
    x, y, l, w, floor, _ = o['order']['bins']['source']
    if abs(p[0]-x) > l/2 or abs(p[1]-y) > w/2:
        return None
    if min(abs(p[2]-floor-.012), abs(p[2]-floor-.036)) > .002:
        return None
    return p, angle


class Arm:
    """Seven-axis kinematics only. The model ends at the palm."""
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(BASE / 'arm.xml'))
        self.d = mj.MjData(self.m)
        self.J = np.empty((6, 7))
        self.i = self.m.body('right_hand_link').id

    def solve(self, xyz, R, seed):
        m, d, i, J = self.m, self.d, self.i, self.J
        d.qpos[:] = seed
        for _ in range(45):
            mj.mj_kinematics(m, d)
            A = R @ d.xmat[i].reshape(3, 3).T
            err = np.empty(6)
            err[:3] = xyz - d.xpos[i]
            err[3:] = .5*np.array([A[2, 1]-A[1, 2], A[0, 2]-A[2, 0], A[1, 0]-A[0, 1]])
            if err @ err < 1e-17 and A.trace() > 2.99:
                if np.any(d.qpos < m.jnt_range[:, 0]+.02) or np.any(d.qpos > m.jnt_range[:, 1]-.02):
                    break
                return d.qpos.copy()
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, J[:3], J[3:], i)
            delta = J.T @ np.linalg.solve(J @ J.T + 1e-7*np.eye(6), err)
            d.qpos[:] += delta / max(1., np.max(abs(delta))/.25)
        raise ValueError('unreachable wrist target')


def ease(seconds):
    n = round(60*seconds)
    for k in range(1, n+1):
        t = k/n
        yield t*t*(3-2*t)


def blend(start, end, duration, phase):
    for f in ease(duration):
        yield start + f*(end-start), phase


class Policy:
    streams = ('ideal', 'mask', 'rgb')
    grip_x = .017
    grip_z = .008
    preload = 5.

    def __init__(self):
        self.arm = Arm()
        params = json.loads((BASE / 'hand.json').read_text())
        self.R, self.offset, self.pre, self.contact, self.force = map(np.array, params)
        self.state = 'look'
        self.color = 'red'
        self.tries = 0
        self.deadline = 2.
        self.home = None

    def transfer(self, q, pose, bin_):
        center, angle = pose
        angle = (angle + np.pi/4) % (2*np.pi) - np.pi/4
        T = yaw(angle)
        R = T @ self.R
        offset = T @ (np.array([self.grip_x, 0, self.grip_z]) - self.offset)
        src = center + offset
        dst = np.r_[bin_[:2], bin_[4]+.012] + offset
        ready = src.copy()
        ready[2] = .155 + offset[2]
        seed = np.array([.1, .1, -.2, 1., .1, 1., -1.7-angle])
        a = self.arm.solve(ready, R, seed)
        duration = max(1.3, abs(a-q[:7]).max()*.68)
        yield from blend(q, np.r_[a, self.pre], duration, 'approach')

        def line(p1, p2, hand, duration, phase):
            nonlocal a
            for f in ease(duration):
                a = self.arm.solve(p1 + f*(p2-p1), R, a)
                yield np.r_[a, hand], phase

        def fingers(start, end, duration, phase):
            yield from blend(np.r_[a, start], np.r_[a, end], duration, phase)

        high = src + [0, 0, .024]
        yield from line(ready, high, self.pre, .85, 'descend')
        yield from line(high, src, self.pre, .5, 'insert')
        yield from fingers(self.pre, self.pre, .2, 'insert')
        squeeze = self.contact + self.force*self.preload
        yield from fingers(self.pre, squeeze, .35, 'pinch')
        yield from fingers(squeeze, squeeze, .2, 'pinch')
        up = src.copy()
        up[2] = offset[2] + .106
        over = dst.copy()
        over[2] = up[2]
        low = dst + [0, 0, .010]
        yield from line(src, up, squeeze, .85, 'lift')
        yield from line(up, over, squeeze, 2., 'carry')
        yield from line(over, low, squeeze, .85, 'lower')
        yield from fingers(squeeze, squeeze, .16, 'lower')
        yield from fingers(squeeze, self.pre, .3, 'release')
        yield from fingers(self.pre, self.pre, .2, 'release')
        yield from line(low, over, self.pre, .8, 'retreat')

    def reset_view(self, q):
        # Called only at transport height, after an empty lift or failed delivery.
        opened = np.r_[q[:7], self.pre]
        yield from blend(q, opened, .25, 'reopen')
        duration = max(1.4, abs(self.home[:7]-q[:7]).max()*.68)
        yield from blend(opened, self.home, duration, 'return')
        yield from blend(self.home, self.home, .4, 'settle')

    def recover(self, cmd):
        if self.tries >= 3:
            self.state = 'stop'
        else:
            self.plan = self.reset_view(cmd)
            self.state = 'recover'

    def step(self, o):
        t, cmd = o['t'], np.asarray(o['cmd'])
        if self.home is None:
            self.home = cmd.copy()
        if self.state == 'look':
            if t > self.deadline:
                self.state = 'stop'
            elif o['stamp'] >= 0:
                pose = pick_pose(o, self.color)
                if self.color == 'red':
                    # Acquire both tools while the arm leaves both views clear.
                    self.blue = pick_pose(o, 'blue')
                    if self.blue is None:
                        pose = None
                if pose is not None:
                    self.start(o, cmd, pose)
            return cmd, 'look'
        if self.state == 'confirm':
            if o['events']['first']:
                self.color = 'blue'
                self.tries = 0
                self.start(o, cmd, self.blue)
            elif t > self.deadline:
                self.recover(cmd)
            return cmd, 'confirm'
        if self.state == 'verify':
            # Blue has no business event. Retry only if still seen in source.
            if t >= self.deadline:
                if pick_pose(o, 'blue') is not None:
                    self.recover(cmd)
                else:
                    self.state = 'done'
            return cmd, 'verify'
        if self.state in ('done', 'stop'):
            return cmd, self.state

        try:
            action = next(self.plan, None)
        except ValueError:
            self.state = 'stop'
            return cmd, 'stop'
        if action is None:
            if self.state == 'recover':
                self.state, self.deadline = 'look', t + .6
            elif self.color == 'red':
                self.state, self.deadline = 'confirm', t + .8
            else:
                self.state, self.deadline = 'verify', t + .25
            return cmd, self.state

        target, phase = action
        if phase == 'carry' and not self.checked:
            self.checked = True
            # Servo deflection is observable without a contact or force sensor.
            error = cmd - np.asarray(o['q'])
            if np.linalg.norm(error[[8, 9, 13, 14, 15, 16]]) < .005:
                self.recover(cmd)
                return cmd, 'empty'
        return target, self.color + '_' + phase

    def start(self, o, cmd, pose):
        self.tries += 1
        self.checked = False
        self.plan = self.transfer(cmd, pose, o['order']['bins'][self.color])
        self.state = 'transfer'
