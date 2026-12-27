"""Registered, synchronous RGB-D from a private kinematic snapshot."""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import mujoco as mj
import numpy as np

_ROOT = Path(__file__).resolve().parent
_CAL = json.loads((_ROOT / 'calib.json').read_text())
_LOCAL = threading.local()


@lru_cache(maxsize=1)
def _load():
    # Publish only completed binaries, including on simultaneous worker startup.
    src = _ROOT / 'raster.cpp'
    tag = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    cache = _ROOT / '.opal_build'
    cache.mkdir(exist_ok=True)
    path = cache / ('rgbd-' + tag + '.so')
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            out = Path(temp) / path.name
            subprocess.run(['c++', '-std=c++17', '-O3', '-ffp-contract=off', '-DNDEBUG',
                            '-shared', '-fPIC', str(src), '-o', str(out)], check=True,
                           env=dict(os.environ, TMPDIR=temp))
            os.replace(out, path)
    fn = ct.CDLL(str(path)).opal_pair
    fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*6 + [ct.c_uint64]*2 + [ct.c_void_p]*4
    fn.restype = None
    return fn


@lru_cache(maxsize=1)
def _cad():
    with np.load(_ROOT / 'geometry.npz') as ar:
        return {key: ar[key] for key in ar.files if key.endswith(('_f', '_v'))}


def _scene(m):
    # Pack local geometry by body. Curved primitives use analytic ray intersections.
    nodes, verts, faces = [], [], []
    geom = mj.mjtGeom
    cube = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    quads = np.array([[0,1,3,2], [4,6,7,5], [0,4,5,1], [2,3,7,6],
                      [0,2,6,4], [1,5,7,3]])
    tris = quads[:, [[0,1,2],[0,2,3]]].reshape(-1,3)
    nv = nf = 0
    drawn = set()
    cad = _cad()
    for i in range(m.ngeom):
        g = m.geom(i)
        bid = int(m.geom_bodyid[i])
        name = m.body(bid).name
        t = m.geom_type[i]
        rgb = np.rint(g.rgba[:3]*255).astype(int)
        kind = 0
        if t == geom.mjGEOM_MESH:
            if bid in drawn:
                continue
            drawn.add(bid)
            v, f = cad[name+'_v'], cad[name+'_f']
            albedo = 206
            if name.startswith('right_hand_'):
                albedo = 172 if name.endswith(('link2','_tip')) else 205
                if name in ('right_hand_link', 'right_hand_index_bend_link'):
                    albedo = 142
            if name in ('xhand_xarm_90_degree_mount','link7'):
                albedo = 126
            rgb = (albedo,)*3
        elif t == geom.mjGEOM_BOX:
            mat = np.empty(9)
            mj.mju_quat2Mat(mat,g.quat)
            v = (cube*g.size) @ mat.reshape(3,3).T + g.pos
            f = tris
        else:
            assert np.allclose(g.quat,[1,0,0,0])
            if t == geom.mjGEOM_CYLINDER:
                kind, radii = 2, g.size[[0,0,1]]
            elif t == geom.mjGEOM_SPHERE:
                kind, radii = 1, g.size[[0,0,0]]
            else:
                assert t == geom.mjGEOM_ELLIPSOID
                kind, radii = 1, g.size
            v, f = np.array([g.pos,radii]), np.empty((0,3))
        nodes.append((bid,kind,nv,len(v),nf,len(f),*rgb))
        verts.append(v)
        faces.append(f)
        nv += len(v)
        nf += len(f)
    params = [_CAL[k] for k in ('fx','fy','cx','cy')] + _CAL['depth_range_m']
    params += [_CAL[k] for k in ('depth_step_m','jitter_m','depth_hole_fraction')]
    for eye, rot in zip(_CAL['eyes_m'],_CAL['R_world_to_camera']):
        params.extend(eye)
        params.extend(np.ravel(rot))
    return (mj.MjData(m), np.asarray(nodes, np.int32),
            np.vstack(verts).astype(np.float32, order='C'),
            np.vstack(faces).astype(np.int32, order='C'), np.asarray(params, np.float32))


def capture(m, d, frame, seed):
    """Render the current qpos, even immediately after mj_step. No changes to m or d."""
    if getattr(_LOCAL, 'model', None) is not m:
        _LOCAL.scene = _scene(m)
        _LOCAL.model = m
    pose, nodes, vertices, faces, params = _LOCAL.scene
    pose.qpos[:] = d.qpos
    mj.mj_kinematics(m, pose)
    h, w = _CAL['height'], _CAL['width']
    ideal = np.empty((2,h,w), dtype=np.float32)
    ids = np.zeros((2,h,w), dtype=np.int32)
    depth = np.empty((2,h,w), dtype=np.float32)
    rgb = np.empty((2,h,w,3), dtype=np.uint8)
    _load()(w,h,len(nodes),nodes.ctypes.data,vertices.ctypes.data,faces.ctypes.data,
            pose.xpos.ctypes.data,pose.xmat.ctypes.data,params.ctypes.data,
            int(frame),int(seed),rgb.ctypes.data,depth.ctypes.data,ideal.ctypes.data,ids.ctypes.data)
    return rgb,ideal,ids
