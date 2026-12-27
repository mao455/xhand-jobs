from kinematics import Pinch,Tip,station,mj,np,Rotation
from math import atan2
from dataclasses import dataclass

@dataclass
class Part:
    id: int
    p: np.ndarray
    R: np.ndarray
    size: np.ndarray

    def inside(self,bin_spec):
        """Projection of the oriented collision box, with the specified 1 mm tolerance."""
        x,y,l,w,z,_=bin_spec
        half=abs(self.R)@self.size*.5
        return (self.p[2]-half[2]>=z-.001 and
                np.all(abs(self.p[:2]-[x,y])+half[:2]<=[l*.5+.001,w*.5+.001]))

    @property
    def top(self):
        return self.p[2]+abs(self.R[2])@self.size*.5

def parse(items):
    result={}
    for it in items:
        if len(it['boxes'])!=1: continue
        size=2*np.asarray(it['boxes'][0]['half'])
        if min(size)<.024 or max(size)>.042: continue
        result[it['id']]=Part(it['id'],np.array(it['p']),np.array(it['R']),size)
    return result

def faces(obj):
    vert=abs(obj.R[2]).argmax()
    if abs(obj.R[2,vert])<.999: return
    for i in range(3):
        if i==vert:continue
        for sign in [1,-1]:
            y=sign*obj.R[:,i]
            angle=atan2(-y[0],y[1])
            yield angle,obj.size[i],obj.size[vert]

class Planner:
    def __init__(self,order):
        self.arm=station(order)
        self.order=order
        m=self.arm.m
        self.nfixed=m.ngeom-8
        self.first_hand=m.geom('right_hand_link_0').id
        self.last_hand=m.geom('right_hand_pinky_tip_0').id
        self.recent={}
        # Request signed distances for nearby contacts.
        m.geom_margin[self.first_hand:self.last_hand+1]=.004
    def load(self,parts):
        m,d=self.arm.m,self.arm.d
        self.byid={}
        for i,v in enumerate(parts.values()):
            d.qpos[19+7*i:22+7*i]=v.p
            d.qpos[22+7*i:26+7*i]=Rotation.from_matrix(v.R).as_quat(scalar_first=True)
            self.byid[v.id]=self.nfixed+i
        self.parts=parts

    def clearance(self,q,h,target=None):
        m,d=self.arm.m,self.arm.d
        d.qpos[:7]=q
        d.qpos[7:19]=h
        mj.mj_fwdPosition(m,d)
        c=d.contact
        ids=c.geom
        a,b=ids[:,0],ids[:,1]
        other=np.where((a<=self.last_hand)&(a>=self.first_hand),b,a)
        hand=((a<=self.last_hand)&(a>=self.first_hand))^((b<=self.last_hand)&(b>=self.first_hand))
        wall=hand&(other<self.nfixed)
        loose=hand&(other>=self.nfixed)&(other!=self.byid.get(target,-1))
        return (c.dist[wall].min(initial=.004),c.dist[loose].min(initial=.004))

    def quality(self,g,p,k):
        arm=self.arm
        q=g.seed(arm,p)
        if np.linalg.norm(g.tcp(arm,q)-p)>.00005:
            return -1.,-1.
        scores=[self.clearance(q,h,k) for h in [g.pre,g.contact]]
        for dz in [.012,.029,.048]:
            q=g.solve(arm,p+[0,0,dz],q)
            scores.append(self.clearance(q,g.pre,k))
        return np.min(scores,axis=0)

    def options(self,k):
        obj=self.parts[k]
        for angle,w,h in faces(obj):
            g=Pinch(w,angle)
            p=obj.p+[0,0,h/2-.006]
            c1,c2=self.quality(g,p,k)
            yield g,p,c1,c2

    def select(self,desired,cmd,fail):
        """Prefer the top of a pile, then clean approaches with little wrist motion."""
        best=None
        bestscore=-1e6
        for k in desired:
            a=self.parts[k]
            if any(b.top>a.top+.006 and np.linalg.norm(a.p[:2]-b.p[:2])<.042
                   for b in self.parts.values()):continue
            for g,p,c1,c2 in self.options(k):
                if c1<.0016 or c2<.0014 or fail.get((k,round(g.angle,1)),0)>=2:continue
                score=(min(c1,c2)*1000+.22*a.top*1000
                       -.55*abs(cmd[6]+1.7+g.angle)
                       -4*fail.get((k,round(g.angle,1)),0))
                if score>bestscore:
                    bestscore=score
                    best=(k,g,p)
        return best

    def spread(self,desired,cmd,attempts):
        # Search 2-D translations, rewarding both wall and inter-part clearance.
        x,y,l,w=self.order['bins']['source'][:4]
        cen=np.array([x,y])
        hw=np.array([l,w])*.5
        directions=np.arange(24)*np.pi/12
        vectors=np.stack([np.cos(directions),np.sin(directions)],axis=1)
        candidates=[]
        for k,a in self.parts.items():
            if a.p[1]>0: continue
            if any(b.top>a.top+.003 and np.linalg.norm(a.p[:2]-b.p[:2])<.037
                   for b in self.parts.values()): continue
            dist=np.linalg.norm(a.p[:2]-cen)
            others=np.array([b.p[:2] for b in self.parts.values() if b.id!=k])
            for length in [.048,.033,.062]:
                end=a.p[:2]+vectors*length
                edge=np.min(hw-abs(end-cen),axis=1)
                away=np.linalg.norm(end[:,None]-others,axis=2).min(axis=1)
                mid=np.linalg.norm((end[:,None]+a.p[:2])*.5-others,axis=2).min(axis=1)
                score=(np.minimum(edge-.050,.009)+np.minimum(away-.078,.010)
                       +np.minimum(mid-.048,0)*2+np.minimum(edge-.031,0)*3)
                score+=.06*(k in desired)+.2*dist-.026*attempts.get(k,0)
                score+=.8*(a.top-.04)
                if k in self.recent:
                    score-=.035*np.maximum(0,vectors@self.recent[k])**6
                for i,v in enumerate(vectors):
                    candidates.append((score[i],k,v,length))
        # Slide an upright part by dragging the top surface. For a tilted part
        # the centre can have no material at that height: sweep in from a side.
        for _,k,v,length in sorted(candidates,key=lambda u:-u[0]):
            a=self.parts[k]
            tilted=max(abs(a.R[2]))<.999
            count=attempts.get(k,0)
            if tilted:
                rear=.041
                depth=.013 if count%2==0 else .017
                length+=.021
                if np.min(hw-abs(a.p[:2]-cen+v*(length-rear)))<.027:continue
            else:
                rear=[.0065,.008,.004,.009][count%4]
                depth=.0022
            p=np.r_[a.p[:2]-rear*v,a.top-depth]
            delta=np.r_[v*length,0.]
            ang=atan2(v[1],v[0])
            angles=[ang,atan2(-v[1],-v[0])]
            for angle in sorted(angles,key=lambda ang:abs(cmd[6]+1.7+ang)):
                g=Tip(angle)
                q=g.seed(self.arm,p)
                if np.linalg.norm(g.tcp(self.arm,q)-p)>.00005:continue
                if tilted and min(self.clearance(q,g.pre))<.001:continue
                for f in [0,.25,.50,.75,1.]:
                    q=g.solve(self.arm,p+delta*f,q)
                    if min(self.clearance(q,g.pre,k))<.0009:break
                else:
                    self.recent[k]=v
                    return k,g,p,delta
        return None
