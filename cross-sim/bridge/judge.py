"""完整版独立裁判。除 J3 新件的检验载荷外，仅读取物理状态。"""
from itertools import product
from copy import deepcopy
from math import acos, atan2, cos, degrees, isfinite, radians, sin
from weakref import WeakKeyDictionary

import mujoco as mj
import numpy as np

EPS = 1e-12  # 浮点末位，不代替工单容差
HZ = 60
_SIGNS = np.array(list(product((-1., 1.), repeat=3)))
_CHAIN_Z = WeakKeyDictionary()


def _box(size, center=(0., 0., 0.)):
    return _SIGNS * (.5 * np.array(size)) + center


def _norm(a):
    return float(np.linalg.norm(a))


def _angle(dot):
    return degrees(acos(min(1., max(-1., float(dot)))))


def _rot(quat):
    r = np.empty(9)
    mj.mju_quat2Mat(r, quat)
    return r.reshape(3, 3)


def _pairs(d):
    for c in d.contact:
        if c.dist <= EPS and not c.exclude:
            yield int(c.geom1), int(c.geom2)


class _Task:
    stages = ()
    duration = 0
    component = True

    def __init__(self, s, m, d):
        self.o, self.p = s['order'], s['parts']
        self.ids = [m.body(name).id for name in self.names]
        j = m.body_jntadr[self.ids]
        if np.any(j < 0) or np.any(m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE):
            raise ValueError("活动件应为独立自由刚体")
        self.q = m.jnt_qposadr[j, None] + np.arange(7)
        self.v = m.jnt_dofadr[j, None] + np.arange(6)
        self.history = dict.fromkeys(self.stages, False)
        self.retry = self.run = 0
        self.first = self.fault = None
        self.complete = False
        self.tick = -1
        self.shadow = None
        self.init(m, d)

    def mark(self, **values):
        for key, value in values.items():
            if value:
                self.history[key] = True

    def aligned(self, m, d):
        # mj_step 后派生几何可能仍属于上一步。只在私有副本上求当前几何、接触。
        if self.shadow is None:
            self.shadow = mj.MjData(m)
        w = self.shadow
        w.qpos[:] = d.qpos
        w.mocap_pos[:] = d.mocap_pos
        w.mocap_quat[:] = d.mocap_quat
        mj.mj_fwdPosition(m, w)
        return w

    def pose(self, d):
        q = d.qpos[self.q]
        return q[:, :3], np.array([_rot(x) for x in q[:, 3:]])

    def speed(self, d, r):
        v = d.qvel[self.v]
        # MuJoCo free joint 的平动在世界系，角速度在本体系。
        spin = (r @ v[:, 3:, None])[..., 0]
        def peak(x):
            return float(np.max(np.abs(x) if self.component else np.linalg.norm(x, axis=1)))
        return peak(v[:, :3]), peak(spin)

    def before(self, m, d, t):
        pass

    def invalid(self, d, t, reason):
        if self.fault is None:
            self.fault = dict(t=float(t) if isfinite(t) else None, reason=reason)
        self.complete = False

    def update(self, m, d, t, clear):
        k = self.tick + 1
        if not isfinite(t) or abs(t - k/HZ) > 1e-7:
            self.invalid(d, t, "expected_60Hz_from_zero")
        self.tick = k
        if not (np.isfinite(d.qpos[self.q]).all() and np.isfinite(d.qvel[self.v]).all()):
            self.invalid(d, t, "nonfinite_state")
        if self.fault:
            return self.events(), dict(t=self.fault['t'], fault=dict(self.fault), success=False)
        pos, rot = self.pose(d)
        lin, ang = self.speed(d, rot)
        slow = bool(lin < self.limits[0]-EPS and ang < self.limits[1]-EPS)
        stats = dict(t=k/HZ, tick=k, clear=bool(clear), linear_peak=lin,
                     angular_peak=ang, slow=slow)
        ok = self.sample(m, d, k/HZ, pos, rot, bool(clear), slow, stats)
        self.run = self.run+1 if ok else 0
        self.complete = bool(self.run >= self.duration+1 and k <= self.o['limit']*HZ)
        if self.complete and self.first is None:
            self.first = k/HZ
        stats.update(stable_samples=self.run, retry=self.retry,
                     success=self.complete, stages=self.history.copy())
        return self.events(), stats

    def events(self):
        return {}

    def result(self):
        return dict(success=self.complete, stages=self.history.copy(), retry=self.retry,
                    first_complete_s=self.first, samples=self.tick+1,
                    fault=None if self.fault is None else self.fault.copy())


class _Archive(_Task):
    names = ['book0', 'book1', 'book2']
    stages = ('scan_pose', 'scanned', 'returned', 'stable')
    duration = 48
    limits = .008, .15

    def init(self, m, d):
        # 同一份接续的物理状态跨单保留首单实测高度。仅缓存数值副本，随 d 回收。
        if d not in _CHAIN_Z or d.time < _CHAIN_Z[d][0]-EPS:
            _CHAIN_Z[d] = (float(d.time), d.qpos[self.q[:, 2]].copy())
        self.home = np.column_stack((np.array(self.p['init'])[:, :2], _CHAIN_Z[d][1]))
        self.reader = np.array([*self.o['station'], .092])
        self.reader[1] += .18
        self.spots = np.array([[x, self.p['dims'][1][1]/2, -.038]
                               for x in (-.020, 0., .020)])
        self.seen = self.inside = self.scanned = False
        self.read_run = 0

    def events(self):
        return dict(scanned=self.scanned)

    def rays(self, m, d, pos, rot):
        w = self.aligned(m, d)
        hits = []
        gid = np.empty(1, dtype=np.int32)
        for point in self.spots @ rot.T + pos:
            delta = point - self.reader
            length = _norm(delta)
            dist = mj.mj_ray(m, w, self.reader, delta/length, None, 1, self.ids[1], gid)
            hits.append(int(gid[0]) if 0 <= dist < length-EPS else None)
        return hits

    def sample(self, m, d, t, p, r, clear, slow, stats):
        delta = p-self.home
        radial = _norm(p[1, :2] - self.o['station'])
        dz = float(delta[1, 2])
        pose = bool(radial <= .026+EPS and .001-EPS <= dz <= .133+EPS
                    and min(r[1, 1, 1], r[1, 2, 2]) > cos(radians(15))+EPS)
        blockers = self.rays(m, d, p[1], r[1]) if pose and not self.scanned else None
        v = d.qvel[self.v[1]]
        speed, spin = _norm(v[:3]), _norm(v[3:])
        if not self.scanned:
            if pose and not self.inside:
                self.retry += int(self.seen)
                self.seen = True
            self.inside = pose
            read = pose and not any(x is not None for x in blockers) and speed < .025-EPS and spin < .35-EPS
            self.read_run = self.read_run+1 if read else 0
            self.scanned = self.read_run >= 19
        ordered = bool(p[0, 1] < p[1, 1] < p[2, 1])
        returned = bool(ordered and np.all(np.abs(delta) < np.array([.014, .012, .004])-EPS)
                        and min(r[:, 2, 2]) > cos(radians(9.9))+EPS
                        and min(r[:, 0, 0]) > cos(radians(15))+EPS)
        ok = self.scanned and returned and slow and clear
        self.mark(scan_pose=pose, scanned=self.scanned, returned=self.scanned and returned,
                  stable=ok and self.run >= 48)
        stats.update(scan_xy=radial, scan_dz=dz, cover_deg=_angle(r[1, 1, 1]),
                     scan_pose=pose, blocked_by=blockers, scan_speed=speed, scan_spin=spin,
                     scan_samples=self.read_run, scanned=self.scanned, home_delta=delta.tolist(),
                     up_deg=[_angle(a) for a in r[:, 2, 2]], x_deg=[_angle(a) for a in r[:, 0, 0]],
                     ordered=ordered, returned=returned)
        return ok


class _Sorting(_Task):
    names = [f'cup{i}' for i in range(3)] + [f'pin{i}' for i in range(8)]
    duration = 60
    limits = .008, .15
    stages = ('mouth', 'transferred', 'counts', 'delivered', 'stable')

    def init(self, m, d):
        self.half = np.array([[.125, .112], [.106, .076], [.106, .076]]) + .0006
        h = self.p['stem'][2]/2
        self.corners = np.vstack((_box(self.p['stem']), [[0., 0., -h], [0., 0., h]]))
        self.lip = .005+self.p['wall']
        self.cap = np.array(self.p['cap'])
        self.bases = {m.geom(f'base{i}').id:i for i in range(3)}
        self.solid = {m.geom(f'{name}{i}').id:i for name in ('stem', 'dome') for i in range(8)}
        self.prev = None
        self.crossed = np.zeros((3, 8), bool)
        self.last = [None]*8
        self.loss = None

    def before(self, m, d, t):
        if self.loss is None:
            z = d.qpos[self.q[:, 2]]
            if not np.isfinite(z).all():
                self.invalid(d, t, 'nonfinite_height')
            elif z.min() < -.025-EPS:
                i = int(z.argmin())
                self.loss = dict(t=float(t), body=self.names[i], z=float(z[i]))
                self.complete = False

    def arrivals(self, pts):
        down = np.zeros_like(self.crossed)
        if self.prev is not None:
            # 逐对杯和杆，在两个杯系样本之间插值到口面。
            dz = self.prev[..., 2]-pts[..., 2]
            take = ((self.prev[..., 2] >= self.lip-EPS) &
                    (pts[..., 2] <= self.lip+EPS) & (dz > EPS))
            c, i, k = np.where(take)
            if len(c):
                a = self.prev[c, i, k]
                f = ((a[:, 2]-self.lip)/dz[c, i, k])[:, None]
                xy = a[:, :2] + f*(pts[c, i, k, :2]-a[:, :2])
                valid = np.all(abs(xy) <= self.half[c]+EPS, axis=1)
                down[c[valid], i[valid]] = True
        self.prev = pts
        self.crossed |= down
        return down

    def sample(self, m, d, t, p, r, clear, slow, stats):
        self.before(m, d, t)
        ct = r[:3].transpose(0, 2, 1)[:, None]
        rel = ct @ r[None, 3:]
        center = (ct @ (p[None, 3:]-p[:3, None])[..., None])[..., 0]
        pts = center[:, :, None, :] + self.corners @ rel.swapaxes(-1, -2)
        down = self.arrivals(pts)
        # 上半椭球在杯坐标三个轴上的精确支持值，下半部不可计入。
        cap_center = pts[:, :, -1]
        scaled = rel*self.cap
        xy2 = np.sum(scaled[..., :2]**2, axis=-1)
        top = cap_center+np.sqrt(xy2+np.maximum(0., scaled[..., 2])**2)
        low = cap_center-np.sqrt(xy2+np.minimum(0., scaled[..., 2])**2)
        extent = np.maximum(np.max(abs(pts[..., :2]), axis=2),
                            np.maximum(top[..., :2], -low[..., :2]))
        in_frame = np.all(extent <= self.half[:, None]+EPS, axis=2)
        bottom = np.minimum(pts[..., 2].min(axis=2), low[..., 2])-.005
        touch = np.zeros((3, 8), bool)
        for g, h in _pairs(self.aligned(m, d)):
            if h in self.bases:
                g, h = h, g
            if g in self.bases and h in self.solid:
                touch[self.bases[g], self.solid[h]] = True
        landed = touch & in_frame & (abs(bottom) <= .001+EPS)
        unique = landed.sum(axis=0) == 1
        owner = np.where(unique, landed.argmax(axis=0), -1)
        for i, c in enumerate(owner.tolist()):
            if c >= 0 and (c != 0 or self.last[i] is not None):
                self.retry += int(self.last[i] is not None and self.last[i] != c)
                self.last[i] = c
        counted = landed & unique[None, :]
        counted[1:] &= self.crossed[1:]
        counts = counted.sum(axis=1).tolist()
        match = counts == list(self.o['counts'])
        xy = np.linalg.norm(p[:3, :2]-self.o['stations'], axis=1)
        parked = bool(np.all(xy <= .016+EPS) and np.max(abs(p[:3, 2])) < .002-EPS
                      and min(r[:3, 2, 2]) >= cos(radians(5))-EPS)
        ok = match and parked and self.loss is None and clear and slow
        self.mark(mouth=self.crossed[1:].any(), transferred=landed[1:].any(),
                  counts=match, delivered=match and parked, stable=ok and self.run >= 60)
        stats.update(cup_error=xy.tolist(), cup_z=p[:3, 2].tolist(),
                     up_deg=[_angle(a) for a in r[:3, 2, 2]], parked=parked,
                     down=np.argwhere(down).tolist(), crossed=self.crossed.tolist(),
                     projection_margin=(self.half[:, None]-extent).tolist(),
                     bottom_dz=bottom.tolist(), base_contact=touch.tolist(),
                     landed=landed.tolist(), owner=owner.tolist(), counts=counts, match=match,
                     loss=None if self.loss is None else self.loss.copy())
        return ok

    def result(self):
        return dict(super().result(), loss=None if self.loss is None else self.loss.copy())


class _Filter(_Task):
    names = ['old', 'new']
    duration = 30
    limits = .010, .15
    component = False
    stages = ('recycled', 'inserted', 'locked', 'prestable', 'proof', 'recovered', 'stable')

    def init(self, m, d):
        self.vertices = np.vstack([
            _box([.026, .026, .052], [0., 0., .026]),
            *[_box([.024, .009, .007], [x, 0., .009]) for x in (-.025, .025)],
            _box(self.o['cap_size'], [0., 0., self.o['cap_center_height']])])
        self.keepers = {m.geom(f'keeper{i}').id:i for i in (0, 1)}
        self.ears = {m.geom(f'new_ear{i}').id:i for i in (0, 1)}
        self.phase = 'waiting'
        self.load_steps = 0
        self.expected_steps = round(self.o['proof_duration']/m.opt.timestep)
        self.inserted = False
        self.starts = self.pre = self.attempt = 0
        self.started = self.deadline = self.failure = None
        self.hits = [None, None]
        self.max_shift = 0.
        self.shift = None

    def geometry(self, p, r):
        old = self.vertices @ r[0].T + (p[0]-self.o['recycle'])
        radius = float(np.abs(old[:, :2]).max())
        lowest = float(old[:, 2].min())
        recycled = radius <= .0861+EPS and abs(lowest) <= .001+EPS
        off = p[1]-self.o['socket']
        xy, z = _norm(off[:2]), float(off[2])
        lock = self.o['lock']
        # 长轴按水平偏航对 180° 取模。
        yaw = atan2(r[1, 1, 0], r[1, 0, 0])-lock
        err = abs(degrees(atan2(sin(2*yaw), cos(2*yaw)))/2)
        lateral = bool(xy <= .005+EPS and r[1, 2, 2] >= cos(radians(3))-EPS and err <= 10+EPS)
        return dict(recycled=recycled, old_extent=radius, old_dz=lowest,
                    new_xy=xy, new_dz=z, tilt_deg=_angle(r[1, 2, 2]), yaw_error_deg=err,
                    lateral=lateral, locked=lateral and abs(z) <= .001+EPS)

    def force(self, d, value):
        # xfrc_applied 是刚体质心处的世界系力和力矩。只占用新件这一行。
        d.xfrc_applied[self.ids[1]] = (0., 0., value, 0., 0., 0.)

    def invalid(self, d, t, reason):
        super().invalid(d, t, reason)
        self.force(d, 0.)

    def abort(self, d, t, reason):
        self.failure = dict(t=float(t), reason=reason, attempt=self.attempt)
        self.phase = 'waiting'
        self.pre = self.run = 0
        self.complete = False
        self.force(d, 0.)

    def monitor(self, m, d, t, p, g):
        if self.phase != 'loading':
            return
        self.shift = _norm(p[1]-self.anchor)
        self.max_shift = max(self.shift, self.max_shift)
        if self.shift > self.o['proof_max_shift']+EPS or not (g['lateral'] and g['recycled']):
            self.abort(d, t, 'shift' if self.shift > self.o['proof_max_shift']+EPS else 'geometry')
            return
        for a, b in _pairs(self.aligned(m, d)):
            if b in self.keepers:
                a, b = b, a
            if a in self.keepers and b in self.ears:
                side = self.keepers[a]
                if self.hits[side] is None:
                    self.hits[side] = dict(t=float(t), ear=self.ears[b])
        if t >= self.started+self.o['proof_duration']-1e-9:
            self.force(d, 0.)
            if self.load_steps != self.expected_steps:
                self.abort(d, t, 'incomplete_load')
            elif None in self.hits:
                self.abort(d, t, 'missing_keeper')
            else:
                self.phase = 'recovering'
                self.deadline = self.started+self.o['proof_duration']+.25
                self.mark(proof=True)

    def before(self, m, d, t):
        if self.phase == 'loading' and not self.fault:
            p, r = self.pose(d)
            if not isfinite(t) or not np.isfinite(p).all() or not np.isfinite(r).all():
                self.invalid(d, t, 'invalid_proof_state')
                return
            self.monitor(m, d, t, p, self.geometry(p, r))
        active = self.phase == 'loading' and not self.fault
        if active:
            expected = self.started+self.load_steps*m.opt.timestep
            if abs(t-expected) > 1e-7:
                self.abort(d, t, 'load_clock')
                return
            self.load_steps += 1
        self.force(d, self.o['proof_force_z'] if active else 0.)

    def sample(self, m, d, t, p, r, clear, slow, stats):
        g = self.geometry(p, r)
        if g['new_xy'] > .045+EPS or g['new_dz'] > .046+EPS:
            self.inserted = False
        if not self.inserted and g['new_xy'] < .026-EPS and g['new_dz'] < .033-EPS:
            self.inserted = True
            self.starts += 1
            self.retry = self.starts-1
        ready = g['recycled'] and g['locked'] and slow and clear
        self.mark(recycled=g['recycled'], inserted=self.inserted, locked=g['locked'])
        if self.phase != 'waiting' and not clear:
            self.abort(d, t, 'hand')
        self.monitor(m, d, t, p, g)
        if self.phase in ('recovering', 'holding'):
            if not ready:
                self.phase = 'recovering'
            if self.phase == 'recovering':
                if t > self.deadline+1e-9:
                    self.abort(d, t, 'recovery_timeout')
                elif ready:
                    self.phase = 'holding'
                    self.mark(recovered=True)
        if self.phase == 'waiting':
            self.pre = self.pre+1 if ready else 0
            if self.pre >= 31:
                self.started = t
                self.load_steps = 0
                self.anchor = p[1].copy()
                self.hits = [None, None]
                self.max_shift = self.shift = 0.
                self.deadline = None
                self.phase = 'loading'
                self.attempt += 1
                self.mark(prestable=True)
        ok = self.phase == 'holding' and ready
        self.mark(stable=ok and self.run >= 30)
        stats.update(g, phase=self.phase, starts=self.starts, delivery=ready, pre_samples=self.pre,
                     attempt=self.attempt, load_start_s=self.started, load_steps=self.load_steps,
                     shift=self.shift,
                     max_shift=self.max_shift, recovery_deadline=self.deadline,
                     keeper_hits=[x.copy() if x else None for x in self.hits],
                     last_failure=self.failure.copy() if self.failure else None)
        return ok

    def result(self):
        return dict(super().result(), phase=self.phase, attempts=self.attempt,
                    last_failure=self.failure.copy() if self.failure else None)


class _Carrier(_Task):
    names = ['carrier', 'part0', 'part1']
    duration = 48
    limits = .010, .18
    stages = ('exited', 'at_goal', 'seated', 'stable')

    def init(self, m, d):
        self.centers = np.array([[x, 0., .006+a['size'][2]/2]
                                 for x, a in zip((-.063, .063), self.p['parts'])])
        self.deck = m.geom('deck').id
        self.platform = m.geom('platform').id
        self.hand = {i for i in range(m.ngeom) if (m.geom(i).name or '').startswith('right_hand_')}
        self.payload = {b:i for i, b in enumerate(self.ids[1:])}
        self.exited = self.in_segment = False
        self.violation = None
        self.on = self.off = self.segments = 0

    def monitor(self, t, p, r):
        delta = (p[1:]-p[0]) @ r - self.centers
        if self.violation is None:
            bad = ((np.abs(delta[:, 0]) > .019+EPS) | (np.abs(delta[:, 1]) > .035+EPS)
                   | (delta[:, 2] < -.004-EPS) | (delta[:, 2] > .012+EPS))
            if bad.any():
                self.violation = dict(t=float(t), parts=np.where(bad)[0].tolist(),
                                      slot_delta=delta.tolist())
                self.complete = False
        # 板底四角和沿 x 两壁顶角构成外包络，排除把手。
        min_y = float(p[0, 1]-.089*abs(r[1, 0])-.042*abs(r[1, 1])+min(0., .016*r[1, 2]))
        self.exited |= min_y > self.o['rack'][1]+.072+EPS
        self.mark(exited=self.exited)
        return delta, min_y

    def before(self, m, d, t):
        q = d.qpos[self.q]
        if not np.isfinite(q).all():
            self.invalid(d, t, 'nonfinite_slot_state')
            return
        self.monitor(t, q[:, :3], _rot(q[0, 3:]))

    def contacts(self, m, d):
        platform = hand = False
        loads = [False, False]
        bodies = m.geom_bodyid
        for g, h in _pairs(self.aligned(m, d)):
            if ((g in self.hand and bodies[h] == self.ids[0]) or
                    (h in self.hand and bodies[g] == self.ids[0])):
                hand = True
            if h == self.deck:
                g, h = h, g
            if g == self.deck:
                if h == self.platform:
                    platform = True
                if bodies[h] in self.payload:
                    loads[self.payload[bodies[h]]] = True
        if hand:
            self.off = 0
            self.on += 1
            if self.on >= 6 and not self.in_segment:
                self.segments += 1
                self.in_segment = True
        else:
            self.on = 0
            self.off += 1
            if self.off >= 12:
                self.in_segment = False
        self.retry = max(0, self.segments-1)
        return platform, loads, hand

    def sample(self, m, d, t, p, r, clear, slow, stats):
        delta, min_y = self.monitor(t, p, r[0])
        platform, loads, hand = self.contacts(m, d)
        offset = p[0]-self.o['goal']
        xy, z = _norm(offset[:2]), float(offset[2])
        yaw = atan2(r[0, 1, 0], r[0, 0, 0])-radians(self.o['yaw_deg'])
        err = abs(degrees(atan2(sin(yaw), cos(yaw))))
        up = float(r[0, 2, 2])
        goal = xy <= .012+EPS and abs(z) < .0015-EPS and err <= 6+EPS and up >= .99863-EPS
        seated = goal and platform and all(loads)
        ok = self.violation is None and self.exited and seated and clear and slow
        self.mark(at_goal=goal, seated=seated, stable=ok and self.run >= 48)
        stats.update(slot_delta=delta.tolist(), stayed=self.violation is None,
                     violation=deepcopy(self.violation), min_y=min_y, exited=self.exited,
                     xy_error=xy, dz=z, yaw_error_deg=err, up=up, at_goal=goal,
                     platform=platform, payload_contact=loads, seated=seated,
                     hand_contact=hand, on=self.on, off=self.off, segments=self.segments)
        return ok

    def result(self):
        return dict(super().result(), violation=deepcopy(self.violation))


class Judge:
    """主控在静置后构造。每拍先 update，每个下一物理步前 before。t 单位为秒。"""
    def __init__(self, s, m, d):
        if s['order'].get('simple'):
            raise ValueError('only full orders are supported')
        task = {'J1': _Archive, 'J2': _Sorting, 'J3': _Filter, 'J4': _Carrier}[s['task']]
        self._task = task(s, m, d)

    def before(self, m, d, t):
        self._task.before(m, d, t)

    def update(self, m, d, t, clear):
        return self._task.update(m, d, t, clear)

    def result(self):
        return self._task.result()
