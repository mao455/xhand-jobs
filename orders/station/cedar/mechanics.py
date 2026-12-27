"""Cedar robot assembly. Geometry and transforms are in link coordinates, SI."""
import csv
from functools import lru_cache
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent
ARM = ROOT / "assets/original/xarm7_original_xhand.urdf"
HAND = ROOT / "assets/hand/xhand_right.urdf"
FACTORY = json.loads((ROOT / "factory.json").read_text())
with (ROOT / "joint.csv").open(newline="") as stream:
    DRIVES = list(csv.DictReader(stream))


def vec(values):
    return " ".join(format(x, ".16g") for x in values)


def rgb(gray):
    return vec([gray] * 3 + [1])


def urdf():
    for path in (ARM, HAND):
        tree = ET.parse(path)
        joints = {j.find("child").get("link"): j for j in tree.findall("joint")}
        for link in tree.findall("link"):
            name = link.get("name")
            if path == ARM and name.startswith("right_hand_"):
                break
            if name == "right_hand_link":
                joint = ET.parse(ARM).find("joint[@name='xhand_mount_joint']")
            else:
                joint = joints.get(name)
            yield path.parent, link, joint


def stl(path):
    return np.fromfile(path, dtype="3f4,(3,3)f4,u2", offset=84)["f1"].copy()


def split(tri, axis, cuts):
    """Vertices of intersections with closed slabs, including cut edge points."""
    values = tri[:, :, axis]
    v = tri.reshape(-1, 3)
    prev, lo = np.empty((0, 3)), -np.inf
    for hi in (*cuts, np.inf):
        ii, jj = np.where((values < hi) != (np.roll(values, -1, axis=1) < hi))
        a, b = tri[ii, jj], tri[ii, (jj+1) % 3]
        t = (hi-a[:, axis]) / (b[:, axis]-a[:, axis])
        edge = a + (b-a)*t[:, None]
        yield np.vstack([prev, v[(v[:, axis] >= lo) & (v[:, axis] <= hi)], edge])
        prev, lo = edge, hi


def slabs(name, tri):
    # Avoid filling the valleys between the palm, knuckles and finger pads.
    if name == "right_hand_link":
        fingers, core, wrist = split(tri, 2, [-.098, -.016])
        yield core
        yield wrist
        for left, right in [(-.06, -.026), (-.026, -.006), (-.006, .015), (.015, .05)]:
            yield fingers[(fingers[:, 0] >= left) & (fingers[:, 0] <= right)]
    elif "thumb_rota_link" in name:
        yield from split(tri, 0, [.009, .048] if name.endswith("1") else [.009])
    elif name.endswith("link1"):
        yield from split(tri, 2, [-.047, -.009])
    elif name.endswith("link2"):
        yield from split(tri, 2, [-.009])
    elif "bend_link" in name:
        yield from split(tri, 0 if "thumb" in name else 2, [.014] if "thumb" in name else [-.006])
    else:
        yield tri.reshape(-1, 3)


def reduce_hull(vertices, tol):
    """Inscribed polytope. Refine the support samples on offending faces."""
    v = np.unique(vertices.astype(np.float64), axis=0)
    v = v[ConvexHull(v).vertices]
    if len(v) < 100:
        return v
    axes = np.asarray(np.meshgrid(*[[-1, 0, 1]]*3)).reshape(3, -1)
    ids = np.unique((v @ axes).argmax(axis=0))
    while True:
        hull = ConvexHull(v[ids])
        new = []
        for start in range(0, len(hull.equations), 128):
            eq = hull.equations[start:start+128]
            proj = v @ eq[:, :3].T
            new.extend(proj.argmax(axis=0)[proj.max(axis=0) + eq[:, 3] > tol])
        if not new:
            return v[ids[hull.vertices]]
        ids = np.unique([*ids, *new])


@lru_cache(maxsize=1)
def robot_template():
    assets, root, motors, contact = (ET.Element(k) for k in ("asset", "worldbody", "actuator", "contact"))
    bodies, joint_names = {}, []
    for folder, link, joint in urdf():
        name = link.get("name")
        hand = name.startswith("right_hand_")
        mount = name == "xhand_xarm_90_degree_mount"
        parent = root if joint is None else bodies[joint.find("parent").get("link")]
        pos, euler = "0 0 0", "0 0 0"
        if joint is not None:
            jname = joint.get("name")
            if jname in FACTORY:
                cal = FACTORY[jname]
                pos = vec(cal[k] for k in ("x", "y", "z"))
                euler = vec(cal[k] for k in ("roll", "pitch", "yaw"))
            else:
                pos, euler = (joint.find("origin").get(k) for k in ("xyz", "rpy"))
        body = bodies[name] = ET.SubElement(parent, "body", name=name, pos=pos, euler=euler,
                                           gravcomp="1" if joint is not None else "0")
        if mount:
            ET.SubElement(body, "inertial", mass=".289", pos=".051 .035 .038",
                          diaginertia=".0003 .0003 .0003")
        else:
            inertial = link.find("inertial")
            assert inertial.find("origin").get("rpy") == "0 0 0"
            tensor = " ".join(inertial.find("inertia").get("i"+k) for k in ("xx","yy","zz","xy","xz","yz"))
            ET.SubElement(body, "inertial", mass=inertial.find("mass").get("value"),
                          pos=inertial.find("origin").get("xyz"), fullinertia=tensor)
        if joint is not None and joint.get("type") == "revolute":
            spec = DRIVES[len(joint_names)]
            assert spec["joint"] == jname
            joint_names.append(jname)
            limit = joint.find("limit")
            bounds = limit.get("lower") + " " + limit.get("upper")
            tau = limit.get("effort")
            ET.SubElement(body, "joint", name=jname, type="hinge", axis=joint.find("axis").get("xyz"),
                          range=bounds, armature=spec["armature"], actuatorgravcomp="true",
                          actuatorfrcrange=f"-{tau} {tau}", solreflimit=".003 1", solimplimit=".95 .99 .001")
            ET.SubElement(motors, "position", name=jname, joint=jname, kp=spec["kp"], kv=spec["kd"],
                          ctrlrange=bounds)
        collision = link.find("collision")
        mesh = collision.find("geometry/mesh")
        path = folder / mesh.get("filename")
        origin = collision.find("origin")
        # Arm envelope STLs are already expressed in the visual link frame.
        if not hand and not mount:
            origin = link.find("visual/origin")
        if hand or mount:
            tri = stl(path).astype(float) * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            pieces = slabs(name, tri)
        else:
            pieces = [None]
        for k, points in enumerate(pieces):
            label = ("adapter" if mount else name) + f"_{k}"
            if points is None:
                ET.SubElement(assets, "mesh", name=label, file=str(path))
            else:
                hull = reduce_hull(points, .000060 if hand else .00010)
                ET.SubElement(assets, "mesh", name=label, vertex=vec(hull.ravel()))
            ET.SubElement(body, "geom", type="mesh", name=label, mesh=label,
                          pos=origin.get("xyz"), euler=origin.get("rpy"),
                          rgba=rgb(.68 if hand else .78), **{"class": "skin" if hand else "hard"})
    assert len(joint_names) == 19
    for a, b in (("link_base", "link1"), ("right_hand_link", "right_hand_index_rota_link1")):
        ET.SubElement(contact, "exclude", body1=a, body2=b)
    return assets, root[0], motors, contact
