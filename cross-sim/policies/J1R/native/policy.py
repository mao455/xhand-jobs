"""J1 autonomous retrieval, right XHand. All distances in metres, angles in radians.

Acquire -> align -> descend -> close -> squeeze -> check -> lift -> clear
 -> outbound -> read [-> dip -> reread -> raise] -> inbound -> settle
 -> lower -> rest -> open -> retract -> verify -> done.
Weak grip or failed lift: release at the rack, reacquire once.
Loss during transport: stop translating, open above the scene. Reassess at rest.
A fresh cycle retains only the original shelf centre and book dimensions.
"""
from collections import deque
import numpy as np
from robot import Robot, rz
from geometry import planes

VERSION = "B"
LIFT = .111
DEPTH = .031
NOMINAL_FORCE = 5.35
RETURN_DX = -.00115
RATE = np.repeat([3./60, 5./60], [7, 12])


def ramp(u):
    u = min(1., max(0., u))
    return u**3 * (10 + u * (-15 + 6*u))


def measure(points,rack):
    """Fit the upright upper body, keeping the rib and the edges out of both fits."""
    x,y,z=points.astype(float).T*1000
    x-=rack[0]*1000
    y-=rack[1]*1000
    roi=(abs(x)<56)&(abs(y)<37)&(z>91)&(z<165)
    if roi.sum()<200:return
    top=np.percentile(z[roi],99)
    H=np.median(z[roi&(z>top-1.8)&(z<top+1.2)])
    if not 145<H<161:return
    side=roi&(abs(x)<25)&(z<H-3)
    left=side&(y<-6)
    right=side&(y>6)
    if min(left.sum(),right.sum())<60:return
    x0,x1=x[left],x[right]
    y0,y1=y[left],y[right]
    xc=np.r_[x0-x0.mean(),x1-x1.mean()]
    yc=np.r_[y0-y0.mean(),y1-y1.mean()]
    slope=(xc@yc)/max(1.,xc@xc)
    theta=np.arctan(slope)
    c=np.cos(theta)
    a,b=np.median(y0-slope*x0),np.median(y1-slope*x1)
    w=(b-a)*c
    if abs(theta)>.14 or not (32<w<43):return
    dy=(a+b)*.5
    inside=roi&(abs(y-slope*x-dy)<.33*w)&(z>H-44)&(z<H-3)
    if min((inside&(x<-18)).sum(),(inside&(x>18)).sum())<20:return
    xx=x+slope*(y-dy)
    xl=np.median(xx[inside&(x<-18)])
    xr=np.median(xx[inside&(x>18)])
    dx=(xl+xr)*.5*c*c
    if not 66<(xr-xl)*c<92:return
    return np.array([rack[0]+dx*.001,rack[1]+(dy+dx*slope)*.001,w*.001,H*.001,theta])

class Policy:
    chain_memory = True
    force = NOMINAL_FORCE

    def __init__(self):
        self.r = Robot()
        self.cycle = 0
        self.anchor = None
        self.dim = None

    def reset(self, o):
        self.cycle = o["cycle"]
        self.rack = np.asarray(o["order"]["rack"], float)
        self.station = np.asarray(o["order"]["station"], float)
        self.attempt = 0
        self.phase = "acquire"
        self.frames = deque(maxlen=3)
        self.stamp = -1.
        self.last = np.array(o["cmd"], dtype=float)
        self.seed = self.last[:7].copy()
        self.started = o["t"]
        self.loss = 0
        self.weak = False

    def fit(self, o):
        if o["stamp"] <= self.stamp:
            return
        self.stamp = o["stamp"]
        self.frames.append(o["target"])
        if len(self.frames) == 3:
            return measure(np.concatenate(self.frames), self.rack)

    def project(self, v):
        U = rz(v[3])
        self.seed = self.r.ik(v[:3]-U@self.offset, U@self.frame, self.seed)
        return np.r_[self.seed, v[4:]]

    def move(self, name, ticks, dest=None):
        self.phase = name
        self.n = 0
        self.ticks = ticks
        self.a = self.v.copy()
        self.b = self.v.copy() if dest is None else dest.copy()

    def at(self, xy, dz, yaw=0., fingers=None):
        return np.r_[xy, self.z+dz, yaw, self.pinch if fingers is None else fingers]

    def start(self, o, g):
        self.attempt += 1
        self.xy = g[:2].copy()
        w, H, self.yaw = g[2:]
        if self.anchor is None:
            self.anchor = self.xy.copy()
            self.dim = g[2:4].copy()
        elif np.all(np.abs(self.dim-g[2:4]) < .001):
            w,H = (self.dim+g[2:4])*.5
        self.z = H-DEPTH
        self.drop = self.anchor + [RETURN_DX, 0.]
        # Keep the opposing contact heights close over the 34 to 41 mm range.
        pitch = np.interp(w, [.034, .041], [-.066, -.141])
        self.frame, self.offset, self.pre, self.touch, self.dq = planes(self.r, w, pitch=pitch)
        self.load = self.force + (.8 if self.attempt > 1 and self.weak else 0.)
        self.pinch = self.touch + self.load*self.dq
        self.startq = self.last.copy()
        self.v = self.at(self.xy, .092, self.yaw, self.pre)
        self.over = self.project(self.v)
        self.loss = 0
        self.weak = False
        self.corrected = False
        self.fall = False
        duration = max(30, int(np.ceil(2.3*np.max(abs(self.over-self.last)/RATE))))
        self.move("align", max(72 if self.cycle==1 and self.attempt==1 else 30, duration))
        print(VERSION, self.cycle, self.attempt, "fit mm/mrad", np.round(g*1000, 3),
              "return mm", np.round(self.drop*1000, 3), flush=True)

    def grip(self, o):
        # Quasi-static projection on the stiffness-scaled normal Jacobian.
        residual = np.asarray(o["cmd"])[7:] - np.asarray(o["q"])[7:]
        return float(self.dq@residual / (self.dq@self.dq))

    @staticmethod
    def bottom(o):
        p = o["target"]
        if len(p) >= 100:
            return float(np.percentile(p[:,2], 2))

    def transport_lost(self, o):
        if self.grip(o) < .7:
            self.loss += 1
        else:
            self.loss = 0
        if self.loss >= 5:
            z = self.bottom(o)
            return z is not None and z < .048
        return False

    def advance(self, o):
        p = self.phase
        scanned = o["events"]["scanned"]
        if p == "align":
            self.move("descend", 48, self.at(self.xy, 0., self.yaw, self.pre))
        elif p == "descend":
            self.move("close", 35, self.at(self.xy, 0., self.yaw, self.touch))
        elif p == "close":
            self.move("squeeze", 17, self.at(self.xy, 0., self.yaw))
        elif p == "squeeze":
            self.move("check", 9)
        elif p == "check":
            f = self.grip(o)
            print("preload proxy", round(f, 3), flush=True)
            if not self.corrected and (f < 3.6 or f > 7.0):
                self.load += np.clip(self.force-f, -2., 2.)
                self.corrected = True
                self.pinch = self.touch + self.load*self.dq
                self.move("squeeze", 12, self.at(self.xy, 0., self.yaw))
            elif f < 2.2 or f > 9.:
                self.weak = f < 2.2
                self.move("rest", 6)
            else:
                self.move("lift", 62, self.at(self.xy, LIFT, self.yaw))
        elif p == "lift":
            self.move("clear", 10)
        elif p == "clear":
            bottom = self.bottom(o)
            print("lift", bottom, "load proxy", round(self.grip(o), 3), flush=True)
            if (bottom is not None and bottom < .094) or self.grip(o) < 1.:
                self.weak = True
                if self.grip(o) < 1.:
                    self.move("rest", 4)
                else:
                    self.move("lower", 70, self.at(self.xy, LIFT-np.clip(
                        bottom-.002, 0., LIFT), self.yaw))
            elif scanned:
                self.move("inbound", 44, self.at(self.drop, LIFT))
            else:
                self.move("outbound", 105, self.at(self.station, LIFT))
        elif p == "outbound":
            self.move("read", 56)
        elif p == "read" and not scanned:
            self.move("dip", 42, self.at(self.station, .071))
        elif p == "dip":
            self.move("reread", 60)
        elif p == "reread":
            self.move("raise", 42, self.at(self.station, LIFT))
        elif p in ("read", "raise"):
            print("scanned", bool(scanned), round(o["t"], 3), flush=True)
            self.move("inbound", 105, self.at(self.drop, LIFT))
        elif p == "inbound":
            self.move("settle", 9)
        elif p == "settle":
            self.move("lower", 69, self.at(self.drop, .001))
        elif p == "lower":
            self.move("rest", 11)
        elif p == "rest":
            dest = self.v.copy()
            dest[4:] = self.pre
            self.move("open", 33, dest)
        elif p == "open":
            self.move("free", 8)
        elif p == "free":
            dest = self.v.copy()
            dest[2] = max(self.z+.101, dest[2])
            self.move("retract", 60, dest)
        elif p == "retract":
            self.phase = "verify"
            self.frames.clear()
            self.started = o["t"]

    def step(self, o):
        if self.cycle != o["cycle"]:
            self.reset(o)
        if self.phase in ("acquire", "verify"):
            g = self.fit(o)
            if g is not None:
                if self.phase == "verify":
                    err = g[:2]-self.anchor
                    print("final offset mm", np.round(err*1000, 3),
                          "yaw", round(g[4], 4), "scan", bool(o["events"]["scanned"]), flush=True)
                    close = abs(err[0])<.010 and abs(err[1])<.008 and abs(g[4])<.10
                    if ((o["events"]["scanned"] and close) or self.attempt >= 2
                            or o["t"] > 27. or self.fall):
                        self.phase = "done"
                if self.phase != "done":
                    self.start(o, g)
            elif o["t"]-self.started > 1.5:
                print("no upright fit", self.phase, flush=True)
                self.phase = "done"
            return self.last.copy(), self.phase
        if self.phase == "done":
            return self.last.copy(), "done"
        if self.phase in ("outbound", "read", "dip", "reread", "raise", "inbound", "settle"):
            if self.transport_lost(o):
                print("load lost", self.phase, o["t"], flush=True)
                self.fall = True
                self.move("rest", 9)
        if self.phase in ("read","reread") and o["events"]["scanned"]:
            self.n = self.ticks
        if self.n >= self.ticks:
            self.advance(o)
            if self.phase == "verify":
                return self.last.copy(), self.phase
        self.n += 1
        u = ramp(self.n/self.ticks)
        self.v = self.a + (self.b-self.a)*u
        if self.phase == "align":
            goal = self.startq + (self.over-self.startq)*u
        else:
            goal = self.project(self.v)
        self.last = np.clip(goal, self.r.lo, self.r.hi)
        return self.last.copy(), self.phase
