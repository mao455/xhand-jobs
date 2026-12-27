"""测试专用。按公开尺寸合成可控刚体状态，刻意不模拟操作策略和装配过程。"""
from math import radians
import numpy as np
import mujoco as mj


def text(v):
    return ' '.join(map(str, v))


def geom(name, size, pos=(0, 0, 0), kind='box', yaw=0, mass=None):
    inertia = '' if mass is None else f' mass="{mass}"'
    return (f'<geom name="{name}" type="{kind}" size="{text(np.array(size)/2)}" '
            f'pos="{text(pos)}" euler="0 0 {yaw}"{inertia}/>')


def body(name, shapes):
    return f'<body name="{name}"><freejoint/>{shapes}</body>'


def fixture(s, supports=False, lift_keepers=0.):
    j, p, o = s['task'], s['parts'], s['order']
    shapes = []
    if j == 'J1':
        for i, dims in enumerate(p['dims']):
            b = geom(f'file{i}', dims)
            if p['ridge'] and i == 1:
                b += geom('spine', [.003, .92*dims[1], .062], [-dims[0]/2-.0015, 0, -.020])
            shapes.append(body(f'book{i}', b))
    if j == 'J2':
        for i in range(3):
            size = [.258, .232, .005] if i == 0 else [.220, .160, .005]
            shapes.append(body(f'cup{i}', geom(f'base{i}', size, [0, 0, .0025])))
        for i in range(8):
            b = geom(f'stem{i}', p['stem'])
            b += geom(f'dome{i}', np.array(p['cap'])*2, [0, 0, p['stem'][2]/2], 'ellipsoid')
            shapes.append(body(f'pin{i}', b))
    if j == 'J3':
        for name in ('old', 'new'):
            b = geom(name+'_spindle', [.026, .026, .052], [0, 0, .026], mass=.025)
            for i, x in enumerate((-.025, .025)):
                b += geom(name+f'_ear{i}', [.024, .009, .007], [x, 0, .009], mass=.004)
            b += geom(name+'_cap', o['cap_size'], [0, 0, .078], mass=.061)
            shapes.append(body(name, b))
        if supports:
            shapes.append(geom('seat_floor', [.102, .102, .012], [*o['socket'][:2], .006]))
            shapes.append(geom('tray_deck', [.184, .184, .006], [*o['recycle'][:2], .003]))
        a = o['entry']
        for i, y in enumerate((-.0335, .0335)):
            c = np.array(o['socket']) + [-y*np.sin(a), y*np.cos(a), .021+lift_keepers]
            shapes.append(geom(f'keeper{i}', [.088, .021, .009], c, yaw=a))
    if j == 'J4':
        shapes.append(geom('platform', [.232, .134, .004], [*o['goal'][:2], .002],
                           yaw=radians(o['yaw_deg'])))
        g = p['grip']
        shapes.append(body('carrier', geom('deck', [.178, .084, .006], [0, 0, .003]) +
                           geom('grip', [g[0], g[1], g[2]-.006], [0, 0, (g[2]+.006)/2])))
        for i, part in enumerate(p['parts']):
            x, y, z = part['size']
            if part['form'] == 'b':
                b = geom(f'load{i}', [x, y, z])
            else:
                b = geom(f'load{i}', [x, z-.0015], [0, 0, .00075], 'cylinder')
                for k, (a, h) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
                    b += geom(f'foot{i}_{k}', [.0036], [a*.245*x, h*.245*x, .0018-z/2], 'sphere')
            shapes.append(body(f'part{i}', b))
    shapes.append('<body name="probe" mocap="true" pos="0 0 2">'
                  '<geom name="right_hand_probe" type="sphere" size=".002"/></body>')
    xml = ('<mujoco><compiler angle="radian"/><option timestep="0.0016666666666666668"/>'
           '<default><geom solref=".005 1"/></default><worldbody>'+''.join(shapes)+'</worldbody></mujoco>')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    x = State(s, m, d)
    x.initial()
    mj.mj_forward(m, d)
    d.time = .5
    return x


class State:
    def __init__(self, s, m, d):
        self.s, self.o, self.p, self.m, self.d = s, s['order'], s['parts'], m, d
        self.home = d.qpos.copy()

    def put(self, name, pos, yaw=0., pitch=0., roll=0.):
        q = np.empty(4)
        mj.mju_euler2Quat(q, np.array([yaw, pitch, roll], float), 'zyx')
        j = self.m.body(name).jntadr[0]
        i = self.m.jnt_qposadr[j]
        self.d.qpos[i:i+7] = [*pos, *q]
        return i

    def velocity(self, name):
        a = self.m.jnt_dofadr[self.m.body(name).jntadr[0]]
        return self.d.qvel[a:a+6]

    def initial(self):
        p, o = self.p, self.o
        if self.s['task'] == 'J1':
            for i, (x, y, _) in enumerate(p['init']):
                self.put(f'book{i}', [x, y, p['dims'][i][2]/2])
        if self.s['task'] == 'J2':
            for i, xy in enumerate(p['cups']):
                self.put(f'cup{i}', [*xy, 0])
            for i, (x, y, a) in enumerate(p['pins']):
                self.put(f'pin{i}', [x, y, .00499+p['stem'][2]/2], a)
        if self.s['task'] == 'J3':
            self.put('old', o['socket'], o['lock'])
            self.put('new', [*p['new'][:2], o['rack'][2]], p['new'][2])
        if self.s['task'] == 'J4':
            self.tray([*p['tray'][:2], o['deck_z']], p['tray'][2], initial=True)
        self.home = self.d.qpos.copy()

    def scan(self, x=0., dz=.040, yaw=0., roll=0.):
        pos = np.array([*self.o['station'], self.p['dims'][1][2]/2])+[x, 0, dz]
        self.put('book1', pos, yaw=yaw, roll=roll)
        return pos

    def sort(self, lift=0., move=0, dest=None):
        i = 0
        for cup in (1, 2):
            for n in range(self.o['counts'][cup]):
                c = dest if i == move and dest is not None else cup
                xy = np.array(self.p['cups'][c])+[(n-1)*.060, 0]
                self.put(f'pin{i}', [*xy, self.p['stem'][2]/2+.00499+lift])
                i += 1

    def lock(self, z=0., dx=0., yaw=0., pitch=0., old_dx=0.):
        self.put('old', np.array(self.o['recycle'])+[old_dx, 0., 0.])
        self.put('new', np.array(self.o['socket'])+[dx, 0., z],
                 yaw=self.o['lock']+yaw, pitch=pitch)

    def tray(self, pos=None, yaw=None, delta=(0., 0., 0.), initial=False, roll=0., gap=-.00001):
        pos = np.array(self.o['goal'] if pos is None else pos)
        a = radians(self.o['yaw_deg']) if yaw is None else yaw
        i = self.put('carrier', pos, yaw=a, roll=roll)
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, self.d.qpos[i+3:i+7])
        for i, part in enumerate(self.p['parts']):
            xy = part['xy'] if initial else [.063*(2*i-1), 0.]
            local = np.array([*xy, .006+part['size'][2]/2+gap])
            if i == 0:
                local += delta
            self.put(f'part{i}', pos+mat.reshape(3, 3) @ local, yaw=a, roll=roll)
