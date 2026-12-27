"""Single-order XHand controller. Joint targets are generated one tick at a time."""
import numpy as np
from robot import Robot
from grasp import Grip, Drag, smooth
from planner import plan, unjam, edge_move

COLORS=('red','blue')
SLOTS=np.array([[-33,-29],[33,29],[-33,29],[33,-29]])

class Policy:
    streams=('clouds',)
    def __init__(self):
        self.r=Robot()
        self.seq=self.run()
        self.misses=[]
        self.count=dict.fromkeys(COLORS,0)
        self.current=None

    def step(self,o):
        self.o=o
        self.actual=np.asarray(o['q'])
        self.cmd=np.asarray(o['cmd'])
        return next(self.seq)

    def wait(self,n,name):
        for _ in range(n):
            yield self.cmd,name

    def joint(self,target,name):
        start=self.cmd.copy()
        delta=target-start
        frames=int(max(31,abs(delta[:7]).max()*37,abs(delta[7:]).max()*23))+1
        for s in smooth(frames):
            yield start+delta*s,name

    def line(self,p,n,name,guard=False):
        start=self.p.copy()
        relief=0.
        for t in smooth(n):
            if name in ('drag','sweep'):
                # A block tipping on edge pushes the hand up. Yield vertically.
                palm=self.r.fk(self.actual)[0]*1000+self.g.offset
                # Back out if a horizontal sweep is loading a trapped part.
                if name=='sweep' and np.linalg.norm(palm[:2]-self.p[:2])>4.1:
                    return False
                height=palm[2]
                excess=height-self.p[2]-1.25
                relief=min(14 if name=='sweep' else 8,relief+min(1.0,max(0,excess*.55)))
            self.p=start+(p-start)*t
            self.p[2]+=relief
            q=self.g.arm(self.r,self.p,self.cmd)
            if guard:
                e=self.cmd[7:]-self.actual[7:]
                if abs(e).max()>.02:
                    return False
            yield np.r_[q,self.cmd[7:]],name
        return True

    def fingers(self,h,n,name):
        start=self.cmd.copy()
        for t in smooth(n):
            yield np.r_[start[:7],start[7:]+(h-start[7:])*t],name

    def loaded(self):
        e=self.cmd-self.actual
        return e[8]>.004 and e[13]+e[15]>.004

    def pixels(self,color,xy,minimum_z=5):
        p=np.asarray(self.o['clouds'][color])*1000
        return np.count_nonzero((p[:,2]>minimum_z)&(((p[:,:2]-xy)**2).sum(1)<27**2))

    def cycle(self,a):
        b=a.block
        color=b.color
        drag=a.kind!='pick'
        g=self.g=Drag(a.yaw) if drag else Grip(a.width,a.yaw,4,3.5)
        self.p=np.r_[a.start[:2],134.]
        seed=self.r.home()
        seed[6]-=a.yaw
        q=g.arm(self.r,self.p,seed)
        yield from self.joint(np.r_[q,g.pre],'aim_'+a.kind+'_'+color)
        yield from self.wait(5,'align')
        if a.kind=='sweep':
            yield from self.line(a.start,53,'approach')
            clear=yield from self.line(a.end,71,'sweep')
            if not clear:
                yield from self.line(self.p-.12*(a.end-a.start)+[0,0,5],9,'backoff')
            yield from self.line(np.r_[self.p[:2],134],34,'rise')
            return False
        if drag:
            yield from self.line(a.start+[0,0,9],34,'approach')
            yield from self.line(a.start-[0,0,1.35],24,'press')
            yield from self.line(a.end-[0,0,1.35],41,'drag')
            yield from self.line(a.end+[0,0,12],15,'free')
            yield from self.line(np.r_[a.end[:2],134],35,'rise')
            return False
        yield from self.line(a.start+[0,0,40],34,'approach')
        ok=yield from self.line(a.start,33,'insert',True)
        yield from self.wait(7,'settle')
        if not ok or abs(self.cmd[7:]-self.actual[7:]).max()>.023:
            yield from self.line(np.r_[self.p[:2],134],48,'withdraw')
            return False
        yield from self.fingers(g.hold,19,'close')
        yield from self.wait(7,'secure')
        lift=np.r_[a.start[:2],106]
        yield from self.line(lift,36,'lift')
        yield from self.wait(8,'inspect')
        seen=self.pixels(color,lift[:2],93)
        other=self.pixels('red' if color=='blue' else 'blue',lift[:2],93)
        if other>max(10,seen):
            yield from self.line(np.r_[lift[:2],75],20,'replace')
            yield from self.fingers(g.pre,15,'reject')
            yield from self.line(lift,20,'back')
            return False
        if not self.loaded() and seen<20:
            yield from self.fingers(g.pre,10,'empty')
            return False
        goal=self.bins[color][:2]+SLOTS[self.count[color]%4]
        n=int(max(61,np.linalg.norm(goal-lift[:2])*.23))
        yield from self.line(np.r_[goal,106],n,'carry_'+color)
        yield from self.line(np.r_[goal,53],24,'lower')
        yield from self.wait(9,'steady')
        valid=self.loaded() or self.pixels(color,goal,51)>16
        yield from self.fingers(g.pre,17,'place_'+color)
        yield from self.wait(6,'release')
        yield from self.line(np.r_[goal,140],29,'retract')
        return valid

    def run(self):
        order=self.o['order']
        self.bins={k:np.array(b)*1000 for k,b in order['bins'].items()}
        src=self.bins['source']
        first=dict(zip(COLORS,order['first']))
        size=np.array(order['drawings'][0][0][1])*1000
        yield from self.wait(8,'observe')
        idle=0
        while True:
            confirmed=self.o['events'].get('first',False)
            want=[k for k in COLORS if self.count[k]<(4 if confirmed else first[k])]
            clouds={}
            for k in COLORS:
                p=np.asarray(self.o['clouds'][k],float)*1000
                clouds[k]=p[p[:,1]<20]
            if not want:
                if confirmed:
                    # A residual cluster overrides the internal pick counter.
                    remaining=[k for k in COLORS if len(clouds[k])>100]
                    if remaining:
                        for k in remaining:self.count[k]=3
                    else:
                        yield self.cmd,'done'
                else:
                    idle+=1
                    yield self.cmd,'confirm'
                    if idle>=90:
                        for k in COLORS:
                            for i in range(first[k]):
                                if self.pixels(k,self.bins[k][:2]+SLOTS[i])<8:
                                    self.count[k]=i
                                    break
                        idle=0
                continue
            a=self.current=plan(clouds,size,src,want,self.misses)
            if a is None or len(self.misses)>=2 and a.kind=='drag':
                a=self.current=unjam(clouds,src,len(self.misses)) or a
            if a is None:
                a=self.current=edge_move(clouds,src,len(self.misses))
            if a is None:
                yield from self.wait(15,'look')
                continue
            delivered=yield from self.cycle(a)
            yield from self.joint(self.r.home(),'return')
            yield from self.wait(10,'observe')
            if a.kind=='pick':
                k=a.block.color
                slot=self.bins[k][:2]+SLOTS[self.count[k]%4]
                delivered=delivered or self.pixels(k,slot)>65
            if delivered:
                self.count[a.block.color]+=1
                self.misses=[]
            else:
                self.misses.append(a.block.xy)
