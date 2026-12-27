"""Two-stage order fulfilment with a lateral two-finger pinch.
observe -> prepare -> choose -> reach/close/lift -> verify -> deliver or release
-> observe. A new pick always uses a fresh view after withdrawing.
"""
from collections import deque, defaultdict
from math import pi, atan2
import numpy as np
from motion import Arm, Motion, PathError, yaw, pose, hand

COLORS = ('red','blue')
CLEAR = .100

class Part:
    def __init__(self,g):
        self.id = g['id']
        self.p = np.asarray(g['p'],float)
        self.R = np.array(g['R'],float).reshape(3,3)
        self.h = np.array(g['boxes'][0]['half'],float)
        self.ext = abs(self.R)@self.h
        self.top = self.p[2]+self.ext[2]
        self.up = np.argmax(abs(self.R[2]))
        self.flat = abs(self.R[2,self.up])
        self.axes = [a for a in range(3) if self.up!=a]
        self.color = None

    def inside(self,b):
        return (abs(self.p[0]-b[0])+self.ext[0]<=b[2]*.5+.00099 and
                abs(self.p[1]-b[1])+self.ext[1]<=b[3]*.5+.00099 and
                self.p[2]-self.ext[2]>=b[4]-.001)

def parts(o):
    return [Part(g) for g in o['geometry'] if len(g['boxes'])==1
            and .012<min(g['boxes'][0]['half']) and max(g['boxes'][0]['half'])<.021]

def wrap(a,reference):
    return reference+(a-reference+pi)%(2*pi)-pi

def gap(c,A,half,obj):
    """Signed separating-axis clearance of finger sweep vs an oriented part."""
    delta = c-obj.p[:2]
    B = obj.R[:2,obj.axes]
    da = abs(delta@A)-half-abs(A.T@obj.R[:2])@obj.h
    db = abs(delta@B)-abs(B.T@A)@half-obj.h[obj.axes]
    return max(da.max(),db.max())

class Grip:
    def __init__(self,obj,k,sign):
        self.obj = obj
        width = 2*obj.h[k]
        self.wide = wide = width>.034
        self.a = a = wrap(atan2(obj.R[1,k],obj.R[0,k])+(pi if sign<0 else 0),
                          atan2(obj.p[1],obj.p[0])-pi/2)
        self.A = yaw(a)[:2,:2]
        self.width = width
        self.key = (k,sign)
        # Ring and little finger are 20 mm apart. The index abduction
        # joint has about 89 mm of leverage at the contact height.
        bend = (.0259+.020*wide-width)/.089
        self.pre = hand(max(-.170,bend-.068),wide)
        self.closed = hand(min(.17,bend+.023),wide)
        self.off = np.array([.00770+.020*wide-width/2,.054-.001*wide,-.1930])
        self.xy = obj.p[:2].copy()
        self.z = obj.top - min(.024,2*obj.h[obj.up]-.0035)
        self.pad = .00225
        self.base = self.z-(obj.p[2]-obj.ext[2])

    def at(self,z,pad=0.,xy=None,a=None):
        if a is None:
            a = self.a
        if xy is None:
            xy = self.xy
        return pose(*xy,z,a,self.off-[pad,0,0])

    def clearance(self,items,b):
        # Side and tip envelopes, with the index a little wider when splayed.
        block = .08
        wall = .08
        for s in (-1,1):
            half = np.array([.0105 if s<0 else .0097,.013])
            c = self.xy+self.A[:,0]*s*(self.width/2+.0105)
            if self.z < b[4]+b[5]+.001:
                wall = min(wall,(np.array(b[2:4])/2-abs(c-b[:2])-abs(self.A)@half).min())
            for item in items:
                if item is self.obj or item.top<self.z-.0002:
                    continue
                if sum((c-item.p[:2])**2)<.0036:
                    block = min(block,gap(c,self.A,half,item))
        self.wall = wall
        self.block = block
        return min(block,wall)

    def pick(self,path):
        path.go('approach',self.at(CLEAR,self.pad),62,self.pre)
        path.go('insert',self.at(self.z,self.pad),52,comp=.95)
        path.wait('settle',7)
        path.go('pinch',self.at(self.z),15,self.closed,comp=.9)
        path.wait('pinch',7)
        path.go('lift',self.at(CLEAR),47,comp=.85)
        path.wait('check',9)

    def drop(self,path,xy,a,z):
        path.go('carry',self.at(CLEAR,0,xy,a),86,speed=1.28)
        path.go('lower',self.at(z,0,xy,a),39,comp=.8)
        path.wait('lower',7)
        path.go('open',self.at(z,self.pad,xy,a),14,self.pre,comp=.85)
        path.wait('open',7)
        path.go('withdraw',self.at(CLEAR,self.pad,xy,a),39,comp=.75)
        path.wait('observe',15)

    def release(self,path):
        path.go('ungrip',self.at(CLEAR,self.pad),14,self.pre)
        path.wait('observe',30)

class Policy:
    streams = ('geometry','rgb','mask')
    def __init__(self):
        self.arm = Arm()
        self.qs = deque()
        self.p = None
        self.votes = defaultdict(float)
        self.fails = defaultdict(int)
        self.g = None
        self.first = False

    def see(self,o):
        items = parts(o)
        if o.get('mask') is not None:
            mask = np.asarray(o['mask'])
            rgb = np.asarray(o['rgb'])
            diff = rgb[...,0].astype(np.int16)-rgb[...,2]
            valid = abs(diff)>55
            ids,d = mask[valid],diff[valid]
            for obj in items:
                votes = d[ids==obj.id]
                if len(votes):
                    self.votes[obj.id] += np.clip(votes.sum()/150,-300,300)
        for obj in items:
            v = self.votes[obj.id]
            obj.color = ('red' if v>0 else 'blue') if abs(v)>1 else None
        for c,other in [('red','blue'),('blue','red')]:
            if sum(x.color==c for x in items)==4:
                for obj in items:
                    if obj.color is None:
                        obj.color = other
        return items

    def commit(self,path):
        self.qs.extend(path.queue)
        self.p = path.p

    def destination(self,items,g):
        box = self.bins[g.obj.color]
        other = [x for x in items if x.inside(box)]
        slots = [np.array(box[:2])+[dx,dy] for dx in (-.036,.036) for dy in (-.032,.032)]
        xy = max(slots,key=lambda p:min((np.linalg.norm(x.p[:2]-p) for x in other),default=.1))
        a = 0. if g.a>-pi/2 else -pi
        return xy,a,box[4]+g.base+.012

    def candidates(self,items,need):
        for obj in items:
            if obj.color not in need or obj.inside(self.bins[obj.color]):
                continue
            if any(x.top>obj.top+.005 and np.linalg.norm(x.p[:2]-obj.p[:2])<.032 for x in items):
                continue
            for k in obj.axes:
                if abs(obj.R[2,k])>.075:
                    continue
                for sign in [1,-1]:
                    g = Grip(obj,k,sign)
                    rel = g.a-atan2(obj.p[1],obj.p[0])
                    if rel> .48 or rel< -pi-.48:
                        continue
                    b = min(self.bins.values(),key=lambda b:np.linalg.norm(obj.p[:2]-b[:2]))
                    c = g.clearance(items,b)
                    if g.wall<-.0008 or c<-.006:
                        continue
                    cost = (.08*abs(rel+pi/2)+.65*g.wide+50*(1-obj.flat)
                            -min(.009,c)*180+max(0,-c)*600 - (obj.top-.035)*28
                            + 5*self.fails[obj.id,g.key]+self.fails[obj.id])
                    yield cost,g

    def rearrange(self,items,need,o):
        b = self.bins['source']
        center = np.array(b[:2])
        options = []
        for x in items:
            if not x.inside(b):
                continue
            if any(y.top>x.top+.003 and np.linalg.norm(x.p[:2]-y.p[:2])<.041 for y in items):
                continue
            # A tangential force on the top face can translate or roll the part.
            # Prefer a free lane to the interior of the bin.
            xy = x.p[:2]
            for a in np.arange(16)*pi/8:
                u = yaw(a)[:2,0]
                end = xy+.035*u
                c = (np.array(b[2:4])/2-abs(end-center)).min()-.023
                for y in items:
                    if y is x or y.top<x.p[2]-x.ext[2]+.001:
                        continue
                    c = min(c,np.linalg.norm(end-y.p[:2])-.042)
                value = min(.03,c)*100+(center-xy)@u*18-3*self.fails['slide',x.id]
                if x.color not in need:
                    value -= 8.
                if x.flat<.995:
                    value += 1.0 + .04*max(0.,(x.top-.04)*1000)
                options.append((value,x,u))
        for value,x,u in sorted(options,key=lambda v:-v[0]):
            turn = self.fails['slide',x.id] % 4
            angle = atan2(x.p[1],x.p[0])-pi/2
            if x.p[0]>.51 or turn:
                angle = (-2.96,-.14,-2.46,-.80)[turn]
            h = hand(.0,False)
            h[4:6] = [1.80,1.68]
            off = [.016,.0499,-.19134]
            tilted = x.flat<.995
            tall = x.ext[2]>.017 and not tilted
            drag = .036 if tall else .023
            start = x.p[:2]+(.004 if tall else -.006)*u
            if tilted:
                # Touch the highest edge and roll it off its support.
                edge = np.where(abs(x.R[2])<.035,0,np.sign(x.R[2]))*x.h
                start = x.p[:2] + x.R[:2]@edge - .003*u
                drag = .020
            # Leave space for the entire distal link inside the rim.
            margin = np.array(b[2:4])/2-.015
            start = np.clip(start,center-margin,center+margin)
            end = start+drag*u
            height = x.top-(.0025 if tilted else .00145 if tall else .00160)
            path = Motion(self.arm,o['cmd'],self.p)
            try:
                path.go('aim',pose(*start,CLEAR,angle,off),62,h)
                path.go('touch',pose(*start,height,angle,off),43,comp=.85)
                path.wait('touch',5)
                path.go('slide',pose(*end,height,angle,off),36 if tall else 43,comp=.8)
                path.go('retreat',pose(*end,CLEAR,angle,off),33,comp=.7)
                path.wait('observe',24)
            except PathError:
                continue
            self.fails['slide',x.id] += 1
            self.commit(path)
            return
        # The wrist can be out of reach halfway through a free-space
        # rotation between two individually feasible poses near the far rim.
        # Retract without turning, then replan from the interior.
        if self.p[0]>.50:
            path = Motion(self.arm,o['cmd'],self.p)
            p = self.p.copy()
            p[0] = .419
            try:
                path.go('recenter',p,65)
            except PathError:
                return 'blocked'
            path.wait('observe',10)
            self.commit(path)
            return
        return 'blocked'

    def decide(self,o):
        items = self.see(o)
        if len(items)!=8:
            return 'sense'
        if self.p is None:
            self.bins = o['order']['bins']
            self.order = o['order']['first']
            path = Motion(self.arm,o['cmd'],None)
            path.home_to(pose(.436,-.110,.120,-1.25,[-.007,.054,-.193]),hand(-.09,False))
            path.wait('observe',10)
            self.commit(path)
            return
        if self.g is not None:
            g = self.g
            obj = next(x for x in items if x.id==g.obj.id)
            path = Motion(self.arm,o['cmd'],self.p)
            lifted = (abs(obj.p[2]-g.obj.p[2]-CLEAR+g.z)<.012 and
                      np.linalg.norm(obj.p[:2]-g.xy)<.015 and
                      g.closed[3]-o['q'][10]>.001)
            if lifted:
                g.drop(path,*self.destination(items,g))
            else:
                self.fails[obj.id,g.key] += 1
                self.fails[obj.id] += 1
                g.release(path)
            self.g = None
            self.commit(path)
            return
        self.first = bool(o['events'].get('first'))
        goal = [4,4] if self.first else self.order
        count = [sum(x.color==c and x.inside(self.bins[c]) for x in items) for c in COLORS]
        need = [c for c,n,t in zip(COLORS,count,goal) if n<t]
        if not need:
            return 'done' if self.first else 'confirm'
        for cost,g in sorted(self.candidates(items,need),key=lambda x:x[0]):
            path = Motion(self.arm,o['cmd'],self.p)
            try:
                g.pick(path)
                test = Motion(self.arm,path.q,path.p)
                g.drop(test,*self.destination(items,g))
            except PathError:
                continue
            self.g = g
            self.commit(path)
            return
        return self.rearrange(items,need,o)

    def step(self,o):
        if not self.qs:
            if o.get('geometry') is None:
                return o['cmd'],'init'
            phase = self.decide(o)
            if not self.qs:
                return o['cmd'],phase
        return self.qs.popleft()
