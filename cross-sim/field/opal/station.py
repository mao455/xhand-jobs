"""Independent opal station. SI units, MuJoCo mj_step, no callbacks."""
import csv
from functools import lru_cache
import json
from math import cos, sin, radians
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from palette import rgba
from optics import capture

__all__ = ['build', 'capture']
_ROOT = Path(__file__).resolve().parent
_MOUNT = 'xhand_xarm_90_degree_mount'
_HOME_Z = .00005
_GREY = '.54 .54 .54 1'
_SLIDE = dict(priority=1, friction='.17 .0004 .00001')


def _str(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return ' '.join(map(str, value))
    return str(value)


def _add(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k: _str(v) for k, v in kw.items()})


def _origin(node):
    origin = node.find('origin')
    return dict(pos=origin.get('xyz'), euler=origin.get('rpy'))


@lru_cache(maxsize=1)
def _robot():
    arm = ET.parse(_ROOT / 'assets/original/xarm7_original_xhand.urdf')
    hand = ET.parse(_ROOT / 'assets/hand/xhand_right.urdf')
    with (_ROOT / 'joint.csv').open() as fp:
        rows = {row['joint']: row for row in csv.DictReader(fp)}
    chain = json.loads((_ROOT / 'factory.json').read_text())
    xml = ET.Element('mujoco', model='opal')
    _add(xml, 'compiler', angle='radian', eulerseq='XYZ', autolimits='true',
         inertiafromgeom='auto', fusestatic='false', alignfree='false')
    opt = _add(xml, 'option', timestep=1/1200, gravity='0 0 -9.81', integrator='implicitfast',
               cone='elliptic', impratio=12, iterations=50, tolerance=1e-10,
               ccd_tolerance=1e-8, ccd_iterations=80)
    _add(opt, 'flag', multiccd='enable')
    default = _add(xml, 'default')
    _add(default, 'geom', rgba=_GREY, condim=3, friction='.62 .0005 .00001',
         solref='.0025 1', solimp='.94 .985 .00045')
    asset = _add(xml, 'asset')
    world = _add(xml, 'worldbody')
    motors = _add(xml, 'actuator')
    contact = _add(xml, 'contact')
    # Two joint housings overlap their sockets even at rest (see MODEL.md).
    _add(contact, 'exclude', body1='link_base', body2='link1')
    _add(contact, 'exclude', body1='right_hand_link', body2='right_hand_index_rota_link1')
    files = {}
    nodes = {}
    archive = np.load(_ROOT / 'geometry.npz')

    def link(name, parent, pose):
        is_hand = name.startswith('right_hand_')
        prefix = 'adapter' if name == _MOUNT else name
        src = (hand if is_hand else arm).find(f"link[@name='{name}']")
        body = _add(parent, 'body', name=name, gravcomp=1, **pose)
        nodes[name] = body
        if name == _MOUNT:
            _add(body, 'inertial', mass=.289, pos='.051 .035 .038',
                 diaginertia='.0003 .0003 .0003')
        else:
            it = src.find('inertial')
            inertia = it.find('inertia')
            assert not np.any(np.fromstring(it.find('origin').get('rpy'), sep=' '))
            _add(body, 'inertial', mass=it.find('mass').get('value'),
                 pos=it.find('origin').get('xyz'),
                 fullinertia=[inertia.get(k) for k in ('ixx','iyy','izz','ixy','ixz','iyz')])
        k = 0
        while (key := f'{name}_c{k}') in archive:
            p = archive[key]
            fn = key + '.msh'
            files[fn] = struct.pack('<4i', len(p), 0, 0, 0) + p.tobytes()
            _add(asset, 'mesh', name=key, file=fn)
            props = dict(group=1, rgba='.8 .8 .8 1')
            if is_hand:
                props.update(priority=2, condim=4, friction='MU .0012 .00002',
                             solref='.0035 1', solimp='.81 .965 .00085', rgba='.68 .68 .68 1')
            _add(body, 'geom', name=f'{prefix}_shell{k}', type='mesh', mesh=key, **props)
            k += 1
        assert k > 0
        return body

    link('link_base', world, {})
    joints = [j for j in arm.findall('joint') if not
              j.find('parent').get('link').startswith('right_hand_')] + hand.findall('joint')
    home = []
    for j in joints:
        name = j.get('name')
        target = j.find('child').get('link')
        pose = _origin(j)
        if name in chain:
            c = chain[name]
            pose = dict(pos=[c[k] for k in ('x','y','z')],
                        euler=[c[k] for k in ('roll','pitch','yaw')])
        node = link(target, nodes[j.find('parent').get('link')], pose)
        if j.get('type') == 'fixed':
            continue
        r = rows[name]
        assert len(home) == int(r['idx'])
        home.append(float(r['home']))
        limits = (r['low'], r['high'])
        tau = float(r['tau'])
        assert np.allclose([float(x) for x in (*limits, tau)],
                           [float(j.find('limit').get(k)) for k in ('lower','upper','effort')])
        _add(node, 'joint', name=name, axis=j.find('axis').get('xyz'), type='hinge',
             range=limits, armature=r['armature'], actuatorgravcomp='true',
             actuatorfrcrange=(-tau, tau), solreflimit='.002 1', solimplimit='.98 .995 .001')
        # Saturate the combined joint effort (including gravity feed-forward).
        # The PD term alone is a request, not the shaft torque.
        _add(motors, 'position', name=name, joint=name, ctrlrange=limits,
             kp=r['kp'], kv=r['kd'], forcelimited='false')
    archive.close()
    return ET.tostring(xml, encoding='unicode'), files, home


def _body(root, name, pos, yaw=0, roll=0, fixed=False):
    body = _add(root, 'body', name=name, pos=pos, euler=[roll, 0, yaw])
    if not fixed:
        _add(body, 'freejoint', name=name+'_free')
    return body


def _shape(body, name, pos, size, kg=None, color=None, kind='box', **props):
    if kg is not None:
        props['mass'] = kg
    if color is not None:
        props['rgba'] = rgba(color)
    if kind == 'box':
        size = [v/2 for v in size]
    _add(body, 'geom', name=name, type=kind, pos=pos, size=size, **props)


def _books(root, p, o):
    x, y = o['rack']
    _shape(root, 'back', (x+.059,y,.024), (.008,.272,.048))
    _shape(root, 'scan_pad', (*o['station'],.0002), (.130,.118,.0004), rgba='.38 .38 .38 1')
    for i, ((u,v,a), dim, color) in enumerate(zip(p['init'], p['dims'], o['sequence'])):
        length, width, height = dim
        z = (width*abs(sin(a)) + height*cos(a))*.5 + _HOME_Z
        book = _body(root, f'book{i}', (u,v,z), roll=a)
        _shape(book, f'file{i}', (0,0,0), dim, .157 if i==1 else .121, color)
        if i != 1:
            _shape(root, f'end{i}', (x,v+(i-1)*(width/2+.010),.034), (.112,.008,.068))
        elif p['ridge']:
            _shape(book, 'spine', (-length/2-.0015,0,-.020), (.003,.92*width,.062), .005, color)


def _cups(root, p, o):
    h = p['wall']
    for i, (xy, color) in enumerate(zip(p['cups'], o['cups'])):
        a,b = (.125,.112) if i == 0 else (.106,.076)
        cup = _body(root, f'cup{i}', (*xy,_HOME_Z))
        _shape(cup, f'base{i}', (0,0,.0025), (2*a+.008,2*b+.008,.005), .220 if not i else .160, color)
        z = .005+h/2
        for k in (-1,1):
            _shape(cup, f'cup{i}_y{k}', (0,k*(b+.002),z), (2*a+.008,.004,h), .029, color)
            if i or k < 0:
                _shape(cup, f'cup{i}_x{k}', (k*(a+.002),0,z), (.004,2*b,h), .024, color)
            if not i:
                _shape(cup, f'gate{k}', (a+.002,k*(b+.032)/2,z), (.004,b-.032,h), .009, color)
                _shape(cup, f'lip{k}', (a+.016,k*.034,.024), (.024,.004,.016), .002, color)
        if not i:
            _shape(cup, 'sill', (a+.002,0,.011), (.004,.064,.012), .004, color)
            _shape(cup, 'chute', (a+.016,0,.015), (.024,.064,.004), .003, color)
    dz = p['stem'][2]/2
    for i, ((x,y,yaw), color) in enumerate(zip(p['pins'], p['colors'])):
        pin = _body(root, f'pin{i}', (x,y,dz+.005+2*_HOME_Z), yaw)
        _shape(pin, f'stem{i}', (0,0,0), p['stem'], p['kg'], color)
        # Both exposed crown forms use the equivalent spherical mass at the rod top.
        rod, crown = p['kg'], .004
        center = dz*crown/(rod+crown)
        sq = np.square(p['stem'])
        tensor = rod*(sq.sum()-sq)/12 + .4*crown*.012**2
        tensor[:2] += rod*center**2 + crown*(dz-center)**2
        _add(pin, 'inertial', pos=(0,0,center), mass=rod+crown, diaginertia=tensor)
        cap = p['cap']
        ball = min(cap) == max(cap)
        _shape(pin, f'dome{i}', (0,0,dz), cap[:1] if ball else cap, .004, color,
               'sphere' if ball else 'ellipsoid')


def _socket(root, p, o):
    seat = _body(root, 'socket', o['socket'], o['entry'], fixed=True)
    _shape(seat, 'seat_floor', (0,0,-.006), (.102,.102,.012), **_SLIDE)
    bin_ = _body(root, 'recycle', o['recycle'], fixed=True)
    _shape(bin_, 'tray_deck', (0,0,-.003), (.184,.184,.006))
    _shape(root, 'rack', (*o['rack'][:2],.008), (.120,.120,.016))
    for i,k in enumerate((-1,1)):
        _shape(seat, f'seat_x{i}', (k*.0475,0,.01275), (.007,.102,.0255), **_SLIDE)
        _shape(seat, f'seat_y{i}', (0,k*.0475,.01275), (.088,.007,.0255), **_SLIDE)
        _shape(seat, f'keeper{i}', (0,k*.0335,.021), (.088,.021,.009), **_SLIDE)
        _shape(seat, f'stop{i}', (-k*.010,k*.0335,.00825), (.008,.021,.0165), **_SLIDE)
        _shape(bin_, f'bin_x{i}', (k*.089,0,.009), (.006,.184,.018))
        _shape(bin_, f'bin_y{i}', (0,k*.089,.009), (.172,.006,.018))
    u,v,a = p['new']
    for name,(x,y,z),yaw,color in [('old', o['socket'],o['lock'],o['old']),
                                  ('new',(u,v,o['rack'][2]),a,o['primary'])]:
        core = _body(root, name, (x,y,z+_HOME_Z), yaw)
        _shape(core, name+'_spindle', (0,0,.026), (.026,.026,.052), .025)
        for i,k in enumerate((-1,1)):
            _shape(core, f'{name}_ear{i}', (k*.025,0,.009), (.024,.009,.007), .004)
        _shape(core, name+'_cap', (0,0,o['cap_center_height']), o['cap_size'], .061, color)


def _carrier(root, p, o):
    z, h = o['deck_z'], p['clearance']
    source = _body(root, 'source', (*o['rack'],z), fixed=True)
    _shape(source, 'shelf', (0,0,-z/2), (.216,.144,z))
    _shape(source, 'fence', (0,-.068,.007), (.212,.008,.014))
    target = _body(root, 'target', o['goal'], radians(o['yaw_deg']), fixed=True)
    _shape(target, 'platform', (0,0,-.002), (.232,.134,.004))
    _shape(target, 'goal_end', (0,.060,.006), (.208,.006,.012))
    x,y,a = p['tray']
    tray = _body(root, 'carrier', (x,y,z+_HOME_Z), a)
    color = o['tray']
    _shape(tray, 'deck', (0,0,.003), (.178,.084,.006), .067, color)
    for i,k in enumerate((-1,1)):
        _shape(source, f'post{i}', (k*.104,0,h/2), (.008,.128,h))
        _shape(source, f'beam{i}', (k*.081,0,h+.003), (.054,.128,.006))
        _shape(target, f'guide{i}', (k*.107,0,.006), (.006,.126,.012))
        _shape(tray, f'rim{i}', (0,k*.040,.011), (.178,.004,.010), .006, color)
        for j,r in enumerate((.039,.087)):
            _shape(tray, f'divider{i}_{j}', (k*r,0,.011), (.004,.076,.010), .003, color)
    length,width,top = p['grip']
    low = .006
    if p['foot']:
        _shape(tray, 'plinth', (0,0,.015), (length+.008,width+.004,.018), .011, color)
        low = .024
    _shape(tray, 'grip', (0,0,(top+low)/2), (length,width,top-low),
           .047 if p['foot'] else .058, o['primary'])
    for i,(part,color) in enumerate(zip(p['parts'],o['payload'])):
        u,v = part['xy']
        r,_,height = part['size']
        pos = (x+cos(a)*u-sin(a)*v, y+sin(a)*u+cos(a)*v, z+_HOME_Z+.006+.00006+height/2)
        item = _body(root, f'part{i}', pos, a)
        if part['form'] == 'b':
            _shape(item, f'load{i}', (0,0,0), part['size'], part['kg'], color)
        else:
            r /= 2
            _shape(item, f'load{i}', (0,0,.00075), (r,(height-.0015)/2),
                   part['kg']-.001, color, 'cylinder')
            for j,(sx,sy) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
                _shape(item, f'foot{i}_{j}', (.49*r*sx,.49*r*sy,.0018-height/2),
                       (.0018,), .00025, color, 'sphere')


def build(s):
    """Release the requested lot from rest at t=0. The caller owns settling."""
    template, files, home = _robot()
    xml = ET.fromstring(template.replace('MU ', f"{float(s['mu'])} "))
    root = xml.find('worldbody')
    _shape(root, 'table', (.530,0,-.030), (.860,1.100,.060), rgba='.735 .735 .735 1')
    jobs = {'J1': _books, 'J2': _cups, 'J3': _socket, 'J4': _carrier}
    jobs[s['task']](root, s['parts'], s['order'])
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'), assets=files)
    d = mj.MjData(m)
    d.qpos[:19] = d.ctrl[:] = home
    mj.mj_forward(m, d)
    return m, d
