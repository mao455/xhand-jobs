"""独立期望与逐拍测试。输入仅取公开工单。"""
from math import acos, pi, radians
import numpy as np
import mujoco as mj

from fixtures import fixture
from judge import Judge
from lots import lot


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def cases():
    for task, names in enumerate((
        'success short_scan unseen ray_left ray_mid ray_right pose speed retry return_edges chain deadline',
        'success short_hold no_entry upwards interpolation rim cap hover retry loss count_lost parking moving',
        'success short_hold one_side no_contact late_recovery recover_boundary shift shift_edge '
        'hand unlocked old_edge insertion speed symmetry transient reproof dynamic lifted_keepers no_load',
        'success short_hold excursion slots height missing_contact off_platform orientation '
        'normal line regrasp speed terminal',
    ), 1):
        for variant in (False, True):
            for name in names.split():
                yield lot(task, 70694+task, variant), name
    pairs = set()
    for seed in range(1, 201):
        s = lot(2, seed, True)
        counts = tuple(s['order']['counts'][1:])
        if counts not in pairs:
            yield s, 'distribution_' + ''.join(map(str, counts))
            pairs.add(counts)
    check(len(pairs) == 8, '八种收料组合')


class Trial:
    def __init__(self, s, records):
        self.f = fixture(s)
        self.s, self.m, self.d = s, self.f.m, self.f.d
        self.records = records
        self.order = 0
        self.new_id = self.m.body('new').id if s['task'] == 'J3' else None
        self.restart()

    def restart(self):
        self.order += 1
        self.j = Judge(self.s, self.m, self.d)
        self.start = self.d.time
        self.k = -1
        self.forces = []
        self.snap()

    def snap(self, clear=True, pulse=None, omit=False):
        self.k += 1
        d, m, j = self.d, self.m, self.j
        status = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.mocap_pos.copy())
        force = d.xfrc_applied.copy()
        if self.new_id is not None:
            force[self.new_id, 2] = 0.
        t = self.k/60
        d.time = self.start+t
        ev, st = j.update(m, d, t, clear)
        check((set(ev) == {'scanned'} and type(ev['scanned']) is bool)
              if self.s['task'] == 'J1' else ev == {}, '公开事件越权或缺失')
        check(j.result()['success'] == st['success'], '终局与逐拍不一致')
        self.st, self.ev = st, ev
        row = dict(order=self.order, t=t, clear=clear, qpos=d.qpos.tolist(), qvel=d.qvel.tolist(),
                   probe=d.mocap_pos.tolist(), events=ev, stats=st, force_z=[])
        self.records.append(row)
        if omit:
            row['missing_before'] = True
        for step in range(0 if omit else 10):
            if pulse and step == 5:
                pulse()
                row['pulse_qpos'] = d.qpos.tolist()
            j.before(m, d, t+step/600)
            if pulse and step == 5:
                d.qpos[:] = status[0]
            if self.new_id is not None:
                z = float(d.xfrc_applied[self.new_id, 2])
                check(z in (0., 2.), '不合规载荷')
                row['force_z'].append(z)
                self.forces.append(z)
                force[self.new_id, 2] = z
            check(np.array_equal(force, d.xfrc_applied), '越权施力')
        for a, b in zip(status, (d.qpos, d.qvel, d.ctrl, d.mocap_pos)):
            check(np.array_equal(a, b), '裁判改动物理状态')
        return st

    def hold(self, n, **kwargs):
        for _ in range(n):
            self.snap(**kwargs)

    def finish(self, expected=False, retry=0, first=None):
        result = self.j.result()
        when = first/60 if first is not None else None
        self.records.append(dict(order=self.order, expected=dict(success=expected, retry=retry,
                                                               first_complete_s=when), result=result))
        check(result['fault'] is None and result['success'] is expected and
              result['retry'] == retry and result['first_complete_s'] == when, str(result))
        return result


def archive(a, name):
    f, d = a.f, a.d
    if name == 'deadline':
        f.scan()
        a.hold(19)
        d.qpos[:] = f.home
        a.hold(2632,clear=False)
        a.hold(49)
        check(a.k == 2700 and a.st['success'], '时限内末拍')
        a.snap()
        return a.finish(first=2700)
    if name == 'chain':
        for i in range(5):
            if i:
                a.restart()
            f.scan(dz=.001)
            a.hold(19)
            check(a.ev['scanned'], '新单未保留整链原始扫描高度')
            d.qpos[:] = f.home
            d.qpos[9] += .003
            a.hold(49)
            res = a.finish(True, first=68)
        a.restart()
        d.qpos[9] += .002
        check(not a.snap()['returned'], '累积偏移随换单移动了归还基准')
        a.records.append(dict(check='drift', result=a.j.result()))
        return res
    if name == 'unseen':
        a.hold(70)
        return a.finish()
    if name.startswith('ray'):
        pos = f.scan()
        ix = ['ray_left', 'ray_mid', 'ray_right'].index(name)
        pt = pos + [(ix-1)*.020, f.p['dims'][1][1]/2, -.038]
        reader = np.array([*f.o['station'], .092])+[0, .18, 0]
        d.mocap_pos[0] = reader+.7*(pt-reader)
        a.hold(20)
        hits = a.st['blocked_by']
        check(hits[ix] is not None and hits.count(None) == 2 and not a.ev['scanned'], '遮挡射线')
        d.mocap_pos[0] = reader+1.2*(pt-reader)
        a.hold(19)
        check(a.ev['scanned'] and a.st['retry'] == 0, '端点后误遮挡或误计重试')
        return a.finish()
    if name == 'pose':
        for x, z, rot, expect in [(.026,.001,0,True), (0,.133,0,True), (.026001,.05,0,False),
                                   (0,.133001,0,False), (0,.05,15,False), (0,.000999,0,False)]:
            f.scan(x,z,radians(rot))
            check(a.snap()['scan_pose'] is expect, '扫描姿态边界')
        return a.finish()
    if name == 'speed':
        f.scan()
        v = f.velocity('book1')
        v[:2] = [.015, .020]
        a.hold(19)
        check(a.st['scan_samples'] == 0, '扫描用平动模长')
        v[:] = 0.
        v[3] = .35
        a.hold(19)
        check(not a.ev['scanned'], '扫描角速严格边界')
        return a.finish()
    f.scan()
    if name == 'retry':
        a.hold(9)
        f.scan(x=.04)
        a.snap()
        f.scan()
        a.hold(18)
        check(not a.ev['scanned'], '离开应中断累计')
        a.snap()
        d.qpos[:] = f.home
        a.hold(2)
        f.scan()
        a.snap()
        check(a.ev['scanned'], '扫描事件应锁存')
        return a.finish(retry=1)
    a.hold(18)
    check(not a.ev['scanned'], '18 拍不能扫码')
    if name == 'short_scan':
        d.qpos[:] = f.home
        a.hold(49)
        return a.finish()
    a.snap()
    check(a.ev['scanned'], '19 拍应扫码')
    d.qpos[:] = f.home
    if name == 'return_edges':
        for axis, lim in enumerate((.014, .012, .004)):
            d.qpos[axis] += lim
            check(not a.snap()['returned'], '归还位置严格边界')
            d.qpos[:] = f.home
        for rot in (dict(roll=radians(9.9)), dict(yaw=radians(15))):
            f.put('book0', f.home[:3], **rot)
            check(not a.snap()['returned'], '归还角度严格边界')
        d.qpos[:] = f.home
        v = f.velocity('book0')
        v[:3] = .0079
        check(a.snap()['slow'], '归还用速度分量')
        v[0] = .008
        check(not a.snap()['slow'], '归还线速度边界')
        v[:] = 0.
        v[-1] = .15
        check(not a.snap()['slow'], '归还角速度边界')
        return a.finish()
    a.hold(48)
    check(not a.st['success'], '归还稳定差一拍')
    a.snap()
    return a.finish(True, first=68)


def sorting(a, name):
    f = a.f
    x, y = f.p['cups'][1]
    w, _, h = np.array(f.p['stem'])/2
    z = .00499+h
    if name == 'moving':
        # 杯上移并偏航，杆中心保持世界高度。过口仅在杯坐标系成立。
        f.put('cup1',[x,y,0],yaw=pi/2)
        f.put('pin0',[x,y+.078,z+.050],yaw=pi/2)
        a.snap()
        f.put('cup1',[x,y,.050],yaw=pi/2)
        check(a.snap()['crossed'][1][0] and a.st['owner'][0]==1, '相对杯系向下穿过')
        return a.finish()
    if name == 'upwards':
        f.sort()
        a.snap()
        f.sort(.06)
        check(not a.snap()['crossed'][1][0], '上行不能计过口')
        return a.finish()
    if name == 'interpolation':
        # 第一段在框外降至框内，交点仍在框外。第二段反向横移，交点恰好落在容差上。
        lip = .005+f.p['wall']
        for off, valid in [(.106601,False), (.106600,True)]:
            f.put('pin0', [x+off+w+.010, y, lip+h+.010])
            a.snap()
            f.put('pin0', [x+off+w-.010, y, lip+h-.010])
            check(a.snap()['crossed'][1][0] is valid, '插值过口边界')
        return a.finish()
    if name == 'no_entry':
        f.sort()
        a.hold(61)
        check(a.st['owner'][0] == 1 and a.st['counts'][1] == 0, '无过口不得交付')
        return a.finish()
    if name == 'parking':
        base = np.array([*f.o['stations'][0], 0])
        for dx, dz, tilt, ok in [(.016,0,5,True),(.016001,0,0,False),
                                 (0,.002,0,False),(0,0,5.001,False)]:
            f.put('cup0', base+[dx,0,dz], roll=radians(tilt))
            check(a.snap()['parked'] is ok, '杯位、杯轴容差')
        return a.finish()
    f.sort(.060)
    a.snap()
    f.sort()
    if name == 'rim':
        for off, valid in [(.106600, True), (.106601, False)]:
            f.put('pin0', [x+off-w, y, z])
            check(a.snap()['landed'][1][0] is valid, '内框全部投影边界')
        return a.finish()
    if name == 'cap':
        for delta, valid in [(0.,True), (.000001,False)]:
            f.put('pin0', [x+.1066-h-f.p['cap'][2]+delta, y, .00499+w], pitch=pi/2)
            check(a.snap()['landed'][1][0] is valid, '侧卧冠部投影')
        return a.finish()
    if name == 'hover':
        f.put('pin0', [x, y, z+.0005])
        a.hold(61)
        check(not a.st['base_contact'][1][0] and not a.st['match'], '悬空误计')
        return a.finish()
    if name == 'retry':
        for dest, retry in [(1,0), (1,0), (2,1), (0,2), (1,3)]:
            f.sort(.06, dest=dest)
            a.snap()
            f.sort(dest=dest)
            check(a.snap()['retry'] == retry, '跨杯重新落底')
        return a.finish(retry=3)
    if name == 'loss':
        a.snap(pulse=lambda: f.put('pin0', [x, y, -.025]))
        check(not a.snap()['loss'], '遗失严格边界')
        a.snap(pulse=lambda: f.put('pin0', [x, y, -.02501]))
        a.hold(61)
        check(a.st['loss']['body'] == 'pin0' and a.st['match'], '拍间遗失未锁存')
        return a.finish()
    a.hold(60)
    check(a.st['match'] and not a.st['success'], '落底计数或稳定差一拍')
    if name == 'short_hold':
        return a.finish()
    a.snap()
    if name == 'count_lost':
        f.sort(.060)
        a.snap()
        check(a.st['stages']['counts'] and not a.st['match'], '历史与终局数量')
        return a.finish(first=62)
    return a.finish(True, first=62)


def filter_change(a, name):
    f = a.f
    if name == 'insertion':
        for xy, z, count in [(.026,.01,0),(.01,.033,0),(.0259,.0329,1),(.045,.046,1),
                             (.01,.01,1),(.0451,.01,1),(.02,.01,2),(.01,.0461,2),(.01,.01,3)]:
            f.lock(z=z, dx=xy)
            check(a.snap()['starts'] == count, '插入双门限')
        return a.finish(retry=2)
    if name == 'old_edge':
        for x, ok in [(.0491,True),(.049101,False)]:
            f.lock(old_dx=x)
            check(a.snap()['recycled'] is ok, '耳尖与回收盘边界')
        f.lock()
        # 旧件侧卧时最低点来自上盖侧面。
        f.put('old', np.array(f.o['recycle'])+[0, .050, f.o['cap_size'][1]/2], roll=pi/2)
        check(a.snap()['recycled'], '回收姿态不要求直立')
        return a.finish()
    if name == 'unlocked':
        for xy, z, pitch, yaw, ok in [(.005,.001,0,10,True), (.005001,0,0,0,False),
                                      (0,.001001,0,0,False),(0,0,3,0,True),
                                      (0,0,3.001,0,False),(0,0,0,10.001,False)]:
            f.lock(z=z, dx=xy, yaw=radians(yaw), pitch=radians(pitch))
            check(a.snap()['locked'] is ok, '锁紧三向和角向边界')
        a.hold(36)
        check(sum(a.forces) == 0, '未锁不得启动')
        return a.finish()
    if name == 'speed':
        f.lock()
        v = f.velocity('old')
        v[:2] = [.006,.008]
        check(not a.snap()['slow'], '平动模长')
        v[:] = 0.
        v[3:5] = [.09,.12]
        check(not a.snap()['slow'], '角速模长')
        return a.finish()
    yaw = pi if name == 'symmetry' else 0
    f.lock(yaw=yaw)
    a.hold(30)
    check(a.st['phase'] == 'waiting' and sum(a.forces) == 0, '预稳定未满')
    if name == 'no_load':
        a.snap(omit=True)
        f.lock(z=.0041)
        a.hold(23,omit=True)
        f.lock()
        a.snap()
        check(a.st['last_failure']['reason']=='incomplete_load', '遗漏外力不能通过检验')
        return a.finish()
    a.snap()
    check(a.st['phase'] == 'loading' and a.forces[-10:] == [2.]*10, '加载起始')
    if name == 'hand':
        a.snap(clear=False)
        check(a.st['last_failure']['reason'] == 'hand' and sum(a.forces[-10:]) == 0., '手未撤开')
        return a.finish()
    if name in ('shift', 'transient'):
        def pulse():
            if name == 'shift':
                f.lock(z=.005, dx=.004)
            else:
                f.lock(old_dx=.06)
        a.snap(pulse=pulse)
        check(a.forces[-10:] == [2.]*5+[0.]*5, '拍间即时卸力')
        a.snap()
        check(a.st['last_failure']['reason'] == ('shift' if name == 'shift' else 'geometry'),
              '检验拍间异常')
        return a.finish()
    if name == 'reproof':
        a.snap(clear=False)
        a.hold(31)
    for i in range(23):
        if name == 'no_contact':
            f.lock(z=.003)
        elif name == 'shift_edge':
            f.lock(z=.006)
        else:
            f.lock(z=.0039, yaw=yaw, pitch=.020 if i < 8 or name == 'one_side' else -.020)
        a.snap()
    check(a.forces[-240:] == [2.]*240, '完整加载 240 物理步')
    delayed = name in ('recover_boundary','late_recovery')
    if delayed:
        f.lock(z=.002)
    else:
        f.lock(yaw=yaw)
    a.snap()
    check(a.forces[-10:] == [0.]*10, '卸力时刻')
    if name in ('one_side', 'no_contact'):
        check(a.st['last_failure']['reason'] == 'missing_keeper', '缺耳接触')
        return a.finish()
    check(a.st['stages']['proof'], '检验成功未保留')
    if name == 'success':
        h0, h1 = a.st['keeper_hits']
        check(h0['t'] < h1['t'], '两侧异时接触')
    if delayed:
        a.hold(15 if name == 'late_recovery' else 14)
        f.lock()
        a.snap()
        if name == 'late_recovery':
            check(a.st['last_failure']['reason'] == 'recovery_timeout', '恢复超时')
            return a.finish()
    a.hold(29)
    check(not a.st['success'], '恢复后稳定差一拍')
    if name == 'short_hold':
        return a.finish()
    a.snap()
    return a.finish(True, first=100 if delayed else 117 if name == 'reproof' else 85)


def carrying(a, name):
    f = a.f
    pos = np.array(f.o['goal'])-[0, 0, .00001]
    yaw = radians(f.o['yaw_deg'])
    f.tray(pos)
    if name in ('slots', 'height'):
        mx = [(.019, .035, 0), (-.019, -.035, 0)] if name == 'slots' else [(0,0,-.004),(0,0,.012)]
        for vec in mx:
            f.tray(pos, delta=np.array(vec)+[0,0,.00001])
            check(a.snap()['stayed'], '留槽含边界')
        f.tray(pos, delta=(0,-.035001,0) if name == 'slots' else (0,0,.012011))
        check(not a.snap()['stayed'], '留槽越界')
        return a.finish()
    if name == 'excursion':
        a.snap(pulse=lambda:f.tray(pos, delta=(.019001,0,0)))
        a.hold(49)
        check(a.st['seated'] and not a.st['stayed'] and
              abs(a.st['violation']['t']-1.5/60) < 1e-9, '留槽拍间复位')
        return a.finish()
    if name == 'missing_contact':
        f.tray(pos, delta=(0,0,.0002))
        a.hold(49)
        check(a.st['stayed'] and a.st['payload_contact'] == [False,True], '托盘工件接触')
        return a.finish()
    if name == 'off_platform':
        f.tray(pos+[0,0,.0002])
        a.hold(49)
        check(a.st['at_goal'] and not a.st['platform'], '目标台接触')
        return a.finish()
    if name == 'orientation':
        for dx, z, err, valid in [(.012,0,6,True), (.012001,0,0,False),(0,.0015,0,False),
                                   (0,0,-6.001,False), (0,0,180,False)]:
            f.tray(np.array(f.o['goal'])+[dx,0,z], yaw=yaw+radians(err))
            check(a.snap()['at_goal'] is valid, '目标位置、偏航不允许掉头')
        return a.finish()
    if name == 'normal':
        for norm, valid in [(.99863,True),(.998629,False)]:
            f.tray(pos, roll=acos(norm))
            check(a.snap()['at_goal'] is valid, '盘面法向')
        return a.finish()
    if name == 'line':
        y = f.o['rack'][1]+.072+.042
        for shift, ok in [(0.,False), (.000001,True), (-.001,True)]:
            f.tray([pos[0], y+shift, pos[2]], 0)
            check(a.snap()['exited'] is ok, '底板过线及锁存')
        return a.finish()
    if name == 'regrasp':
        for on, n, segments in [(1,5,0),(0,1,0),(1,6,1),(0,11,1),(1,6,1),(0,12,1),
                                 (1,5,1),(1,1,2)]:
            f.d.mocap_pos[0] = pos+[0,0,.042] if on else [0,0,2]
            a.hold(n, clear=False)
            check(a.st['hand_contact'] == bool(on) and a.st['segments'] == segments, '接触段门限')
        return a.finish(retry=1)
    if name == 'speed':
        v = f.velocity('part1')
        v[:3] = .0099
        check(a.snap()['slow'], '分量速度')
        v[0] = .010
        check(not a.snap()['slow'], '线速度严格边界')
        v[:] = 0.
        v[-1] = .18
        check(not a.snap()['slow'], '角速度严格边界')
        return a.finish()
    a.hold(48)
    check(a.st['seated'] and not a.st['success'], '落座稳定差一拍')
    if name == 'short_hold':
        return a.finish()
    a.snap()
    if name == 'terminal':
        a.snap(clear=False)
        return a.finish(first=49)
    return a.finish(True, first=49)


def dynamic(s, name, records):
    # 单独的受力复核夹具。负对照只改变压板高度，保留同样的新芯质量和初态。
    normal = name == 'dynamic'
    f = fixture(s, supports=True, lift_keepers=0. if normal else .010)
    m, d = f.m, f.d
    d.time = 0.
    f.lock(z=.00005)
    f.put('old', np.array(f.o['recycle'])+[0.,0.,.00005])
    records.append(dict(kind='release', qpos=d.qpos.tolist(), qvel=d.qvel.tolist(),
                        mass=m.body_mass.tolist(), keeper_raise=0 if normal else .010))
    mj.mj_step(m, d, 300)
    j = Judge(s,m,d)
    load = 0
    i = m.body('new').id
    first = None
    for k in range(97):
        event, st = j.update(m,d,k/60,True)
        check(not event, 'J3 无公开事件')
        if st['success'] and first is None:
            first = k/60
        records.append(dict(t=k/60, events=event, stats=st))
        if k == 96:
            break
        for n in range(10):
            t = (10*k+n)/600
            j.before(m,d,t)
            force = d.xfrc_applied
            if np.any(force):
                check(np.count_nonzero(force)==1 and force[i,2] == 2., '新芯质心载荷')
                load += 1
            records.append(dict(step=t, z=float(force[i,2]), qpos=d.qpos.tolist(),
                                qvel=d.qvel.tolist()))
            mj.mj_step(m,d)
    result = j.result()
    records.append(dict(expected=dict(success=normal), loaded_steps=load, result=result))
    check(not np.any(d.xfrc_applied), '复验结束需处于卸力状态')
    check(result['success']==normal and result['first_complete_s']==first, '物理复核终局')
    if normal:
        check(load==240 and .004 <= st['max_shift'] <= .006 and all(st['keeper_hits']),
              '物理复核受力、双侧限位')
    else:
        check(result['last_failure']['reason']=='shift' and not result['stages']['proof'],
              '抬高压板理应导致位移超差')
    return result


def run_case(s, name, records):
    if name in ('dynamic','lifted_keepers'):
        return dynamic(s, name, records)
    return {'J1':archive, 'J2':sorting, 'J3':filter_change,
            'J4':carrying}[s['task']](Trial(s, records), name)
