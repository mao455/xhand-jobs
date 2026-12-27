"""Cedar. The controller owns time, command shaping and camera scheduling."""
import importlib.util
from math import sin, cos, radians
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj

__all__ = ["build", "capture"]


def _sibling(name):
    # A host may load just station.py by absolute path in a shared interpreter.
    # Avoid changing its import path or picking up similarly named modules.
    path = Path(__file__).resolve().with_name(name+".py")
    spec = importlib.util.spec_from_file_location("_cedar_"+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_robot = _sibling("mechanics")
_camera = _sibling("optics")
rgba = _sibling("palette").rgba
vec, rgb = _robot.vec, _robot.rgb

_RELEASE = .00005
_ZERO = (0, 0, 0)


def _body(parent, name, xyz, yaw=0, roll=0, free=False):
    item = ET.SubElement(parent, "body", name=name, pos=vec(xyz), euler=vec([roll, 0, yaw]))
    if free:
        ET.SubElement(item, "freejoint", name=name+"_free")
    return item


def _piece(body, name, size, pos=_ZERO, mass=0, color=None, surface="hard", shape="box"):
    # All box dimensions are full lengths. Other shapes take MuJoCo radii.
    radii = [d/2 for d in size] if shape == "box" else size
    shade = rgba(color) if color else rgb(.58 if surface == "slide" else .66)
    return ET.SubElement(body, "geom", name=name, type=shape, size=vec(radii), pos=vec(pos),
                         rgba=shade, **({"mass": str(mass)} if mass else {}), **{"class": surface})


def build(s,install):
    """Make one unstepped model and its release state."""
    xml = ET.Element("mujoco", model="cedar")
    ET.SubElement(xml, "compiler", angle="radian", eulerseq="XYZ", autolimits="true",
                  fusestatic="false", alignfree="false")
    ET.SubElement(xml, "option", timestep=str(1/1200), gravity="0 0 -9.81", solver="Newton",
                  integrator="implicitfast", cone="elliptic", impratio="20", iterations="35",
                  tolerance="1e-10", ccd_tolerance="1e-8", ccd_iterations="60")
    defs = ET.SubElement(xml, "default")
    for priority, (material, mu) in enumerate((("hard", .62), ("slide", .17), ("skin", s["mu"]))):
        group = ET.SubElement(defs, "default", **{"class": material})
        soft = material == "skin"
        ET.SubElement(group, "geom", priority=str(priority), condim="4" if soft else "3",
                      friction=vec([mu, .0012, .0001]), solref=".0045 1" if soft else ".0025 1",
                      solimp=".72 .96 .001" if soft else ".92 .99 .0005")
    asset, arm, drive, exclusions = _robot.robot_template()
    xml.append(asset)
    world = ET.SubElement(xml, "worldbody")
    world.append(arm)
    _piece(world, "table", (.860, 1.100, .060), (.530, 0, -.030)).set("rgba", rgb(.47))
    install(world, True)
    xml.extend([exclusions, drive])
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mj.MjData(m)
    d.qpos[:19] = d.ctrl[:] = [float(j["home"]) for j in _robot.DRIVES]
    mj.mj_forward(m, d)
    return m, d


def capture(m, d, frame, seed):
    return _camera.expose(m, d, frame, seed, _robot)
