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


def _archive(world, o, p):
    x, y = o["rack"]
    _piece(world, "back", (.008, .272, .048), (x+.059, y, .024))
    _piece(world, "scan_pad", (.130, .118, .0004), (*o["station"], .0002)).set("rgba", rgb(.36))
    for i, ((l, w, h), (bx, by, r), color) in enumerate(zip(p["dims"], p["init"], o["sequence"])):
        z = (h*cos(r) + w*abs(sin(r)))/2 + _RELEASE
        book = _body(world, f"book{i}", (bx, by, z), roll=r, free=True)
        _piece(book, f"file{i}", (l, w, h), mass=.157 if i == 1 else .121, color=color)
        if i != 1:
            _piece(world, f"end{i}", (.112, .008, .068), (x, by+(i-1)*(w/2+.010), .034))
        elif p["ridge"]:
            _piece(book, "spine", (.003, .92*w, .062), (-l/2-.0015, 0, -.020), .005, color)


def _batch(world, o, p):
    h = p["wall"]
    for i, (xy, c) in enumerate(zip(p["cups"], o["cups"])):
        cup = _body(world, f"cup{i}", (*xy, _RELEASE), free=True)
        l, w = (.250, .224) if i == 0 else (.212, .152)
        _piece(cup, f"base{i}", (l+.008, w+.008, .005), (0, 0, .0025), .160 if i else .220, c)
        for sign in (-1, 1):
            _piece(cup, f"wall{i}_y{sign}", (l+.008, .004, h),
                   (0, sign*(w/2+.002), .005+h/2), .029, c)
            if i or sign < 0:
                _piece(cup, f"wall{i}_x{sign}", (.004, w, h),
                       (sign*(l/2+.002), 0, .005+h/2), .024, c)
        if i == 0:
            for sign in (-1, 1):
                _piece(cup, f"cheek{sign}", (.004, .080, h), (.127, sign*.072, .005+h/2), .009, c)
                _piece(cup, f"lip{sign}", (.024, .004, .016), (.141, sign*.034, .024), .002, c)
            _piece(cup, "sill", (.004, .064, .012), (.127, 0, .011), .004, c)
            _piece(cup, "spout", (.024, .064, .004), (.141, 0, .015), .003, c)
    hz = p["stem"][2]/2
    for i, ((x, y, a), c) in enumerate(zip(p["pins"], p["colors"])):
        pin = _body(world, f"pin{i}", (x, y, .005+2*_RELEASE+hz), a, free=True)
        _piece(pin, f"stem{i}", p["stem"], mass=p["kg"], color=c)
        axes = p["cap"]
        sphere = max(axes) == min(axes)
        _piece(pin, f"dome{i}", axes[:1] if sphere else axes, (0, 0, hz), .004, c,
               shape="sphere" if sphere else "ellipsoid")


def _bayonet(world, o, p):
    socket = _body(world, "socket", o["socket"], o["entry"])
    _piece(socket, "seat_floor", (.102, .102, .012), (0, 0, -.006), surface="slide")
    rx, ry, rz = o["rack"]
    _piece(world, "rack", (.120, .120, rz), (rx, ry, rz/2))
    tray = _body(world, "recycle", o["recycle"])
    _piece(tray, "tray_deck", (.184, .184, .006), (0, 0, -.003))
    for i, sign in enumerate((-1, 1)):
        _piece(socket, f"seat_x{i}", (.007, .102, .0255), (sign*.0475, 0, .01275), surface="slide")
        _piece(socket, f"seat_y{i}", (.088, .007, .0255), (0, sign*.0475, .01275), surface="slide")
        _piece(socket, f"keeper{i}", (.088, .021, .009), (0, sign*.0335, .021), surface="slide")
        _piece(socket, f"stop{i}", (.008, .021, .0165), (-sign*.010, sign*.0335, .00825), surface="slide")
        _piece(tray, f"tray_x{i}", (.006, .184, .018), (sign*.089, 0, .009))
        _piece(tray, f"tray_y{i}", (.172, .006, .018), (0, sign*.089, .009))
    x, y, a = p["new"]
    for key, xyz, angle, c in (("old", o["socket"], o["lock"], o["old"]),
                               ("new", (x, y, rz), a, o["primary"])):
        b = _body(world, key, (*xyz[:2], xyz[2]+_RELEASE), angle, free=True)
        _piece(b, key+"_spindle", (.026, .026, .052), (0, 0, .026), .025)
        for i, sign in enumerate((-1, 1)):
            _piece(b, key+f"_ear{i}", (.024, .009, .007), (sign*.025, 0, .009), .004)
        _piece(b, key+"_cap", o["cap_size"], (0, 0, o["cap_center_height"]), .061, c)


def _delivery(world, o, p):
    z = o["deck_z"]
    source = _body(world, "source", (*o["rack"], z))
    clear = p["clearance"]
    _piece(source, "shelf", (.216, .144, z), (0, 0, -z/2))
    _piece(source, "fence", (.212, .008, .014), (0, -.068, .007))
    target = _body(world, "target", o["goal"], radians(o["yaw_deg"]))
    _piece(target, "platform", (.232, .134, .004), (0, 0, -.002))
    _piece(target, "buffer", (.208, .006, .012), (0, .060, .006))
    x, y, a = p["tray"]
    base = z+_RELEASE
    carrier = _body(world, "carrier", (x, y, base), a, free=True)
    c = o["tray"]
    _piece(carrier, "deck", (.178, .084, .006), (0, 0, .003), .067, c)
    for i, sign in enumerate((-1, 1)):
        _piece(source, f"post{i}", (.008, .128, clear), (sign*.104, 0, clear/2))
        _piece(source, f"lintel{i}", (.054, .128, .006), (sign*.081, 0, clear+.003))
        _piece(target, f"guide{i}", (.006, .126, .012), (sign*.107, 0, .006))
        _piece(carrier, f"rail{i}", (.178, .004, .010), (0, sign*.040, .011), .006, c)
        for j, dx in enumerate((.039, .087)):
            _piece(carrier, f"rim{i}_{j}", (.004, .076, .010), (sign*dx, 0, .011), .003, c)
    l, w, h = p["grip"]
    bottom = .006
    if p["foot"]:
        _piece(carrier, "pedestal", (l+.008, w+.004, .018), (0, 0, .015), .011, c)
        bottom = .024
    _piece(carrier, "grip", (l, w, h-bottom), (0, 0, (h+bottom)/2),
           .047 if p["foot"] else .058, o["primary"])
    for i, (spec, color) in enumerate(zip(p["parts"], o["payload"])):
        dx, dy = spec["xy"]
        hh = spec["size"][2]/2
        pos = (x+cos(a)*dx-sin(a)*dy, y+sin(a)*dx+cos(a)*dy, base+.006+hh+_RELEASE+.00006)
        part = _body(world, f"part{i}", pos, a, free=True)
        if spec["form"] == "b":
            _piece(part, f"load{i}", spec["size"], mass=spec["kg"], color=color)
        else:
            r = spec["size"][0]/2
            _piece(part, f"load{i}", (r, hh-.00075), (0, 0, .00075),
                   spec["kg"]-.001, color, shape="cylinder")
            for k in range(4):
                loc = ((2*(k%2)-1)*.49*r, (2*(k//2)-1)*.49*r, .0018-hh)
                _piece(part, f"foot{i}_{k}", (.0018,), loc, .00025, color, shape="sphere")


def build(s):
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
    dict(J1=_archive, J2=_batch, J3=_bayonet, J4=_delivery)[s["task"]](world, s["order"], s["parts"])
    xml.extend([exclusions, drive])
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mj.MjData(m)
    d.qpos[:19] = d.ctrl[:] = [float(j["home"]) for j in _robot.DRIVES]
    mj.mj_forward(m, d)
    return m, d


def capture(m, d, frame, seed):
    return _camera.expose(m, d, frame, seed, _robot)
