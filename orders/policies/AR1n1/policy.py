"""Two-stage colour sorting. All observations enter via step()."""
import numpy as np
from math import pi,ceil
from robot import Robot
import vision,grip,planning

COLORS=('red','blue')

def ease(u):
    return u*u*(3-2*u)

class Policy:
    streams=('rgb','depth')
    def __init__(self):
        self.robot=Robot()
        self.program=self.run()
        self.log=[]
        self.need_image=False

    def step(self,o):
        self.o=o
        return next(self.program)

    def record(self,*args):
        self.log.append((round(self.o['t'],3),*args))

    def wait(self,n,name):
        for i in range(n):
            yield self.cmd,name

    def move(self,dest,dt,name):
        q=self.cmd
        n=ceil(60*max(dt,abs(q[:7]-dest[:7]).max()*.59,abs(q[7:]-dest[7:]).max()*.35))
        for i in range(1,n+1):
            self.cmd=q+(dest-q)*ease(i/n)
            yield self.cmd,name

    def ik(self,xy,z,yaw,start=None):
        p,M=grip.pose(np.r_[xy,z]/1000,yaw)
        return self.robot.ik(p,M,self.robot.home() if start is None else start)
    
    def vertical(self,xy,z,yaw,up=282):
        # Sample a vertical path, tracking a continuous inverse-kinematics branch.
        arm=self.ik(xy,up,yaw)
        curve=[arm]
        for h in np.linspace(up,z,9)[1:]:
            arm=self.ik(xy,h,yaw,arm)
            curve.append(arm)
        return np.array(curve)
    
    def follow(self,curve,f,dt,name,guard=False):
        n=ceil(dt*60)
        self.blocked=False
        for i in range(1,n+1):
            if guard and i>7:
                err=self.o['q'][7:]-f
                if np.max(abs(err))>.013:
                    self.blocked=True
                    self.record('blocked',i,n,err.round(3))
                    # Unload immediately along the descent line. The measured
                    # joints lag the last request by several control ticks.
                    s=ease(max(0,i-5)/n)*(len(curve)-1)
                    k=int(s)
                    self.cmd=np.r_[curve[k]+(curve[k+1]-curve[k])*(s-k),f]
                    yield self.cmd,'backoff'
                    return
            s=ease(i/n)*(len(curve)-1)
            k=min(int(s),len(curve)-2)
            arm=curve[k]+(curve[k+1]-curve[k])*(s-k)
            self.cmd=np.r_[arm,f]
            yield self.cmd,name

    def look(self):
        yield from self.move(self.park,.92,'observe')
        yield from self.wait(11,'settle')
        self.need_image=True
        yield self.cmd,'scan'
        while self.o['rgb'] is None:
            yield self.cmd,'scan'
        cloud=vision.points(self.o['rgb'],self.o['depth'],self.o['calib'])
        self.need_image=False
        self.cloud=cloud[cloud[:,1]<self.source[1]+109]
        self.blocks=vision.detect(self.cloud,self.dims)
    
    def held(self):
        e=self.cmd-self.o['q']
        return e[8:10].sum()>.009 and e[[13,14,15,16]].sum()>.010

    def pick(self,p):
        f=grip.hand(p.width+6)
        c=grip.hand(p.width,.037)
        path=self.vertical(p.xy,p.height,p.yaw)
        self.record('pick',p.block.color,p.xy.round(1),round(p.height,1),round(p.yaw,2),p.width,round(p.wall,1),round(p.space,1))
        yield from self.move(np.r_[path[0],f],1.13,'approach')
        yield from self.wait(4,'ready')
        cautious=min(p.wall,p.space)<4.5 or p.block.score<.22
        yield from self.follow(path,f,1.95 if cautious else 1.24,'lower',True)
        if self.blocked:
            yield from self.move(np.r_[path[0],f],1.,'retreat')
            return False
        yield from self.wait(8,'align')
        yield from self.move(np.r_[path[-1],c],.27,'close')
        yield from self.wait(6,'grip')
        yield from self.follow(path[::-1],c,.85,'lift')
        yield from self.wait(7,'check')
        self.record('load',(self.cmd[7:]-self.o['q'][7:]).round(3))
        return self.held()
    
    def place(self,p):
        col=p.block.color
        n=self.count[col]
        box=self.bins[COLORS[col]]
        offset=[[32,32],[-32,-32],[32,-32],[-32,32]][min(n,3)]
        xy=box[:2]+offset
        a=np.clip(round(p.yaw/(pi/2)),-1,1)*(pi/2)
        path=self.vertical(xy,194,a)
        c=self.cmd[7:]
        yield from self.move(np.r_[path[0],c],1.32,'carry')
        yield from self.follow(path,c,.64,'deliver')
        yield from self.wait(7,'check')
        ok=self.held()
        self.record('release',col,xy.round(1),ok)
        f=grip.hand(p.width+14)
        yield from self.move(np.r_[path[-1],f],.24,'open')
        yield from self.wait(5,'clear')
        yield from self.follow(path[::-1],f,.57,'withdraw')
        if ok:self.count[col]+=1

    def reposition(self,b,edge=False):
        # One nearly vertical fingertip. Pull from a point behind the centre.
        delta=self.source[:2]-b.xy
        attempt=sum(np.linalg.norm(prev-b.xy)<16 for prev,_ in self.drags)
        dirs=np.arange(24)*pi/12.
        u=np.column_stack((np.cos(dirs),np.sin(dirs)))
        available=self.source[2:4]/2-abs(b.xy+u*40-self.source[:2])
        gap=np.min(available,axis=1)
        for other in self.blocks:
            if other is b or np.linalg.norm(other.xy-b.xy)<20:continue
            dist=np.linalg.norm(b.xy+u*40-other.xy,axis=1)
            gap=np.minimum(gap,dist-25.)
        merit=np.minimum(gap,51)-.14*np.linalg.norm(u*40-delta,axis=1)
        for dd in self.drags[-3:]:
            if np.linalg.norm(dd[0]-b.xy)<10:merit-=np.maximum(0,u@dd[1]-.75)*65
        direct=u[merit.argmax()]
        self.drags.append((b.xy,direct))
        trail=([7.,4.,10.] if edge else [6.,0.,-5.,3.,-2.])[attempt%(3 if edge else 5)]
        start=np.clip(b.xy-direct*trail,self.source[:2]-self.source[2:4]/2+[10,13],
                     self.source[:2]+self.source[2:4]/2-[10,13])
        shift=direct*(36. if edge else 43.)
        self.record('pull',start.round(1),shift.round(1),b.top)
        f=np.array([.27,.0,.35,0,.01,.01,1.09,.1,.01,.01,.01,.01])
        M=grip.rx(-.38)@grip.DOWN
        def solve(point,h,seed):
            palm=(np.r_[point,h]-[-4.,103.6,-145.68])/1000
            return self.robot.ik(palm,M,seed)
        q=solve(start,126,self.robot.home())
        yield from self.move(np.r_[q,f],1.1,'reach')
        yield from self.move(np.r_[solve(start,b.top+8,q),f],.76,'aim')
        yield from self.wait(8,'hover')
        z=b.top-([3.4,4.5,2.5][attempt%3] if edge else [.92,1.1,.83,1.3,.96][attempt%5])
        yield from self.move(np.r_[solve(start,z,self.cmd),f],.42,'touch')
        yield from self.wait(4,'touch')
        end=start
        for i in range(1,55):
            if np.max(abs(self.o['q'][7:]-f))>.095:break
            end=start+shift*ease(i/54)
            self.cmd=np.r_[solve(end,z,self.cmd),f]
            yield self.cmd,'pull'
        yield from self.move(np.r_[solve(end,b.top+15,self.cmd),f],.34,'unload')
        yield from self.move(np.r_[solve(end,130,self.cmd),f],.68,'lift_tip')

    def separate(self,b):
        # Avoid pressing into a part on top of the intended target. Move
        # the highest local obstruction first, then re-scan in the next loop.
        cloud=self.cloud
        if b is not None:
            near=np.linalg.norm(cloud[:,:2]-b.xy,axis=1)<22.
            if np.count_nonzero(near&(cloud[:,2]>b.top+2))<5:
                yield from self.reposition(b)
                return
            peak=cloud[near][cloud[near,2].argmax(),:2]
        else:
            peak=cloud[cloud[:,2].argmax(),:2]
        near=np.linalg.norm(cloud[:,:2]-peak,axis=1)<34
        level=np.quantile(cloud[near,2],.993)
        cap=cloud[near&(cloud[:,2]>level-2.8),:2].mean(0)
        high=next((v for v in self.blocks if np.linalg.norm(v.xy-cap)<21 and v.top>level-3),None)
        if high is None:
            self.record('ridge',cap.round(1),round(level,1))
            high=vision.Block(cap,level,self.dims,0.,0,0.)
            yield from self.reposition(high,True)
        else:
            yield from self.reposition(high)

    def run(self):
        self.cmd=np.array(self.o['cmd'])
        order=self.o['order']
        self.bins={k:np.array(v)*1000 for k,v in order['bins'].items()}
        self.source=self.bins['source']
        self.dims=np.rint(np.array(order['drawings'][0][0][1])*1000)
        self.count=np.zeros(2,int)
        self.first=np.array(order['first'])
        self.park=np.r_[self.ik([480,180],350,0),grip.hand(40)]
        self.fail=[]
        self.drags=[]
        while True:
            yield from self.look()
            stage2=self.o['events']['first']
            if not stage2 and np.all(self.count>=self.first):
                yield from self.wait(40,'await_first')
                continue
            if stage2 and not len(self.cloud):
                self.record('clear',self.count.copy())
                while True: yield self.cmd,'done'
            opts=planning.choices(self.blocks,self.cloud,self.source,self.fail)
            p=next((p for p in opts if stage2 or self.count[p.block.color]<self.first[p.block.color]),None)
            if p is None or p.wall<.7 or len(self.fail)>=3 or p.space< -7:
                if len(self.cloud):
                    yield from self.separate(None if p is None else p.block)
                    self.fail=[]
                else:
                    yield from self.wait(30,'review')
                continue
            if (yield from self.pick(p)):
                yield from self.place(p)
                self.fail=[]
            else:
                self.fail.append(p)
