"""Private CPU rasterizer for synchronized registered camera exposures."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from weakref import WeakKeyDictionary

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
_CAL = json.loads((ROOT / "calib.json").read_text())
_WH = _CAL["width"], _CAL["height"]
_PAR = np.array([_CAL[k] for k in ("fx","fy","cx","cy")] + _CAL["depth_range_m"]
                + [_CAL[k] for k in ("depth_step_m", "jitter_m", "depth_hole_fraction")]
                + np.ravel(_CAL["eyes_m"]).tolist() + np.ravel(_CAL["R_world_to_camera"]).tolist(),
                dtype=np.float64)
_local = threading.local()


@lru_cache(maxsize=1)
def _backend():
    # dlopen keeps the mapping alive. Each first load has a private build dir.
    from pathlib import Path
    import hashlib, os
    src=ROOT/'camera.cpp'
    lib=ROOT/(hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            so=work+'/camera.so'
            subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',so],check=True)
            os.replace(so,lib)
    draw=ct.CDLL(str(lib)).draw
    draw.restype = None
    draw.argtypes = [ct.c_int]*3 + [ct.c_void_p]*6 + [ct.c_uint64]*2 + [ct.c_void_p]*4
    return draw


# Triangles wind outwards. Pixel coordinates use integer centres.
_BOX = np.array([[x,y,z] for z in (-1,1) for y in (-1,1) for x in (-1,1)], dtype=float)
_FACES = np.array([[0,2,1],[1,2,3],[4,5,6],[5,7,6],[0,1,4],[4,1,5],
                   [2,6,3],[3,6,7],[0,4,2],[2,4,6],[1,3,5],[3,7,5]])


@lru_cache(maxsize=4)
def _round(cylinder):
    # Equally spaced meridians. At r=17 mm the chord error is under 0.04 mm.
    theta = np.arange(48)*np.pi/24
    rings = []
    for a in ([-1,1] if cylinder else np.linspace(-np.pi/2, np.pi/2, 25)):
        r, h = (1, a) if cylinder else (np.cos(a), np.sin(a))
        rings.append(np.column_stack((r*np.cos(theta), r*np.sin(theta), np.full(48, h))))
    i = np.arange((len(rings)-1)*48)
    j = (i//48)*48+(i+1)%48
    faces = [np.stack(t, axis=1) for t in ((i,j,i+48),(j,j+48,i+48))]
    if cylinder:
        rings.append([[0,0,-1],[0,0,1]])
        faces.extend([np.stack((i, i*0+96, j), axis=1),
                      np.stack((i+48, j+48, i*0+97), axis=1)])
    return np.vstack(rings), np.vstack(faces)


@lru_cache(maxsize=1)
def _shells(robot):
    shells = []
    for folder, link, joint in robot.urdf():
        for visual in link.findall("visual"):
            orig = visual.find("origin")
            assert orig.get("rpy") == "0 0 0"
            offset = np.fromstring(orig.get("xyz"), sep=" ")
            geom = visual.find("geometry")
            if geom.find("mesh") is not None:
                mesh = geom.find("mesh")
                raw = robot.stl(folder / mesh.get("filename"))
                v, ix = np.unique(raw.reshape(-1,3), axis=0, return_inverse=True)
                v = v * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                f = ix.reshape(-1,3)
            else:
                v = _BOX*np.fromstring(geom.find("box").get("size"), sep=" ")/2
                f = _FACES
            color = visual.find("material/color")
            gray = 208 if visual.find("material").get("name") == "White" else 164
            if color is not None:
                gray = int(np.mean(np.fromstring(color.get("rgba"), sep=" ")[:3])*223)
            shells.append((link.get("name"), v+offset, f, [gray]*3))
    return shells


def _prepare(m, robot):
    groups, points, triangles = [], [], []
    nv = nf = 0

    def add(body, v, f, color):
        nonlocal nv, nf
        channels = sum(int(c) << (8*k) for k,c in enumerate(color))
        groups.append((body, nv, len(v), nf, len(f), channels))
        points.append(v)
        triangles.append(f)
        nv += len(v)
        nf += len(f)

    for name, v, f, rgb in _shells(robot):
        add(m.body(name).id, v, f, rgb)
    for g in range(m.ngeom):
        typ = m.geom_type[g]
        if typ == mj.mjtGeom.mjGEOM_MESH:
            continue  # link collisions have separate visual shells
        sizes = m.geom_size[g].copy()
        if typ == mj.mjtGeom.mjGEOM_BOX:
            v, f = _BOX, _FACES
        else:
            cylinder = typ == mj.mjtGeom.mjGEOM_CYLINDER
            v, f = _round(cylinder)
            if cylinder:
                sizes = sizes[[0,0,1]]
            elif typ == mj.mjtGeom.mjGEOM_SPHERE:
                sizes[:] = sizes[0]
            else:
                assert typ == mj.mjtGeom.mjGEOM_ELLIPSOID
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, m.geom_quat[g])
        add(m.geom_bodyid[g], (v*sizes) @ mat.reshape(3,3).T + m.geom_pos[g], f,
            np.rint(255*m.geom_rgba[g,:3]))
    return (np.array(groups, np.int32), np.ascontiguousarray(np.vstack(points), np.float32),
            np.ascontiguousarray(np.vstack(triangles), np.int32))


def expose(m, d, frame, seed, robot):
    # mj_step leaves derived variables at the beginning of the step.
    # Forward only the joints on a private data object at the supplied qpos.
    if not hasattr(_local, "models"):
        _local.models = WeakKeyDictionary()
    if m not in _local.models:
        _local.models[m] = _prepare(m,robot)
    groups, xyz, faces = _local.models[m]
    if getattr(_local, "latest", None) is not m:
        _local.latest, _local.scratch = m, mj.MjData(m)
    scratch = _local.scratch
    scratch.qpos[:] = d.qpos
    mj.mj_kinematics(m, scratch)
    w, h = _WH
    rgb = np.empty((2,h,w,3), np.uint8)
    ideal = np.empty((2,h,w), dtype=np.float32)
    ids = np.zeros((2,h,w), dtype=np.int32)
    depth = np.empty((2,h,w), np.float32)
    _backend()(w, h, len(groups), _PAR.ctypes.data, groups.ctypes.data, xyz.ctypes.data,
               faces.ctypes.data, scratch.xpos.ctypes.data, scratch.xmat.ctypes.data,
               int(seed), int(frame), rgb.ctypes.data, depth.ctypes.data,ideal.ctypes.data,ids.ctypes.data)
    return rgb,ideal,ids
