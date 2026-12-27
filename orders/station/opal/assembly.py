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
    assert color is None
    if kind == 'box':
        size = [v/2 for v in size]
    _add(body, 'geom', name=name, type=kind, pos=pos, size=size, **props)


def build(s,install):
    """Release the requested lot from rest at t=0. The caller owns settling."""
    template, files, home = _robot()
    xml = ET.fromstring(template.replace('MU ', f"{float(s['mu'])} "))
    root = xml.find('worldbody')
    _shape(root, 'table', (.530,0,-.030), (.860,1.100,.060), rgba='.735 .735 .735 1')
    install(root, False)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'), assets=files)
    d = mj.MjData(m)
    d.qpos[:19] = d.ctrl[:] = home
    mj.mj_forward(m, d)
    return m, d
