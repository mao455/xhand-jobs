"""Single-episode pick, separate and sort controller."""
from kinematics import np, interp, line, DOWN
from plan import Planner, parse

COLORS=('red','blue')
HIGH=.164
UP=np.array([0.,0.,1.])

def height(p,z):
    return np.array([p[0],p[1],z])

class Policy:
    streams=('geometry','mask','rgb')

    def __init__(self):
        self.routine=None
        self.colors={}
        self.attempts={}
        self.fail={}
        self.trace=False

    def step(self,o):
        self.obs=o
        if self.routine is None:
            self.routine=self.run(o['order'])
        return next(self.routine)

    def perceive(self):
        o=self.obs
        self.parts=parse(o['geometry'])
        mask=o.get('mask')
        if mask is not None:
            for k in self.parts:
                if k in self.colors:continue
                rgb=o['rgb'][mask==k]
                if len(rgb):
                    signal=rgb[:,0].astype(float)-rgb[:,2]
                    vote=np.sum(np.sign(signal[abs(signal)>80]))
                    if abs(vote)>=2:self.colors[k]='red' if vote>0 else 'blue'
        for c in COLORS:
            if list(self.colors.values()).count(c)==4:
                for k in self.parts:
                    self.colors.setdefault(k,COLORS[1-COLORS.index(c)])
        self.pl.load(self.parts)

    def issue(self,cmd,phase):
        self.cmd=cmd
        yield cmd,phase

    def hold(self,n,phase):
        for _ in range(n):yield self.cmd,phase

    def joint_move(self,q,phase):
        u=self.cmd
        n=max(32,int(max(np.max(abs(u[:7]-q[:7]))*41,np.max(abs(u[7:]-q[7:]))*26))+1)
        for a in interp(u,q,n):
            yield from self.issue(a,phase)

    def approach(self,g,p):
        q=np.r_[g.seed(self.arm,height(p,HIGH)),g.pre]
        # A high neutral waypoint for wide changes in wrist roll.
        if abs(q[6]-self.cmd[6])>1.9 or any(
                min(self.pl.clearance(a[:7],a[7:]))<.004 for a in interp(self.cmd,q,21)):
            yield from self.joint_move(self.neutral,'orient')
        yield from self.joint_move(q,'approach')
        yield from self.hold(6,'align')

    def travel(self,g,p,q,n,phase):
        u=self.cmd
        path=line(self.arm,g,p,q,u[:7],n)
        for a in path:
            yield from self.issue(np.concatenate((a,u[7:])),phase)

    def fingers(self,h,n,phase):
        u=self.cmd
        for cmd in interp(u,np.r_[u[:7],h],n):
            yield from self.issue(cmd,phase)

    def drop_site(self,c):
        x,y=self.order['bins'][c][:2]
        slots=[np.array([x+dx,y+dy,.077]) for dx in [-.036,.036] for dy in [-.032,.032]]
        return max(slots,key=lambda u:min(.06,min(np.linalg.norm(u[:2]-o.p[:2]) for o in self.parts.values())))

    def pick(self,k,g,p,dest):
        top=height(p,HIGH)
        yield from self.approach(g,p)
        yield from self.travel(g,top,p+.026*UP,35,'descend')
        yield from self.travel(g,p+.026*UP,p,23,'insert')
        yield from self.hold(9,'seat')
        yield from self.fingers(g.contact,8,'touch')
        yield from self.fingers(g.grip,8,'pinch')
        yield from self.hold(7,'secure')
        high=height(p,max(.122,p[2]+.059))
        yield from self.travel(g,p,high,42,'lift')
        yield from self.hold(8,'check')
        self.perceive()
        rel=self.parts[k].p-high
        if np.linalg.norm(rel)>.028 or self.colors.get(k) is None:
            if self.trace:print('miss',k,rel,self.colors.get(k))
            self.fail[k,round(g.angle,1)]=self.fail.get((k,round(g.angle,1)),0)+1
            yield from self.fingers(g.pre,12,'reset')
            yield from self.travel(g,high,top,22,'withdraw')
            return
        waypoint=height(dest,high[2])
        n=max(54,int(np.linalg.norm(high-waypoint)*230))
        yield from self.travel(g,high,waypoint,n,'carry')
        yield from self.travel(g,waypoint,dest,23,'lower')
        yield from self.hold(10,'settle')
        yield from self.fingers(g.contact,6,'unload')
        yield from self.fingers(g.pre,7,'release')
        yield from self.hold(7,'clear')
        yield from self.travel(g,dest,height(dest,HIGH),33,'withdraw')

    def slide(self,k,g,p,delta):
        self.attempts[k]=self.attempts.get(k,0)+1
        yield from self.approach(g,p)
        yield from self.travel(g,height(p,HIGH),p+.014*UP,42,'point')
        yield from self.travel(g,p+.014*UP,p,22,'press')
        yield from self.hold(5,'touch_top')
        # Monitor vertical and tangential deflection during the slide. A corner
        # rolling up under the fingertip can greatly increase the normal load.
        relief=0.
        for point in interp(p,p+delta,int(np.linalg.norm(delta)*1100)):
            lag=g.tcp(self.arm,self.obs['q'])-g.tcp(self.arm,self.cmd)
            if lag[2]>.0028 or lag[:2]@delta[:2]<-.010*np.linalg.norm(delta):
                relief+=min(.001,max(.0004,lag[2]-.0025))
            q=g.solve(self.arm,point+relief*UP,self.cmd)
            yield from self.issue(np.r_[q,g.pre],'spread')
        p=p+relief*UP
        yield from self.travel(g,p+delta,p+delta+.014*UP,18,'detach')
        yield from self.travel(g,p+delta+.014*UP,height(p+delta,HIGH),40,'withdraw')
        yield from self.hold(16,'observe')

    def run(self,order):
        self.cmd=np.array(self.obs['cmd'])
        self.pl=Planner(order)
        self.arm=self.pl.arm
        self.order=order
        self.neutral=self.arm.home()
        self.neutral[:7]=self.arm.ik([.44,-.03,.325],DOWN,self.neutral)
        while not self.obs.get('geometry'):
            yield from self.hold(1,'observe')
        while True:
            self.perceive()
            first=self.obs['events'].get('first',False)
            remaining=dict(zip(COLORS,[4,4] if first else order['first']))
            bins=order['bins']
            pending=[]
            for k,a in self.parts.items():
                color=self.colors.get(k)
                if color is not None and a.inside(bins[color]):
                    remaining[color]-=1
                else:
                    pending.append(k)
            # Geometry determines when to wait. Only the business event
            # authorizes the switch to four of each colour.
            if not any(remaining.values()):
                if first and not pending:
                    yield from self.hold(10,'done')
                    continue
                if not first and all(self.parts[k].inside(bins['source']) for k in pending):
                    yield from self.hold(10,'confirm')
                    continue
            desired=[k for k in pending if remaining.get(self.colors.get(k),0)>0]
            opt=self.pl.select(desired,self.cmd,self.fail)
            if self.trace:
                print(round(self.obs['t'],2),remaining,'wanted',desired,'pick' if opt else 'spread',end=' ')
            if opt:
                k,g,p=opt
                if self.trace:print(k,round(g.angle,2),p,flush=True)
                yield from self.pick(k,g,p,self.drop_site(self.colors[k]))
            else:
                hidden=[k for k in pending if k not in self.colors]
                slide=self.pl.spread(desired or hidden,self.cmd,self.attempts)
                if slide:
                    if self.trace:print(slide[0],round(slide[1].angle,2),slide[2],slide[3],flush=True)
                    yield from self.slide(*slide)
                else:
                    yield from self.joint_move(self.neutral,'survey')
            yield from self.hold(8,'observe')
