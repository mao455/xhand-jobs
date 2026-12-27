"""Rank vertical grasps by clearance, accessibility, height and previous attempts."""
import numpy as np
from robot import rz
from movement import Grip

class Picker:
    def __init__(self,lib,bins):
        self.lib=lib
        self.bins=bins
        self.center=np.array(bins['source'][:2])
        self.half=np.array(bins['source'][2:4])*.5
        self.pts={g:np.concatenate([lib['pts%d_%d'%(g,i)] for i in range(2)]) for g in range(26,41,2)}
        self.fail=[]
    def clearance(self,pts,pos,yaw,b,src):
        """Approximate the vertical swept volume of both open and closed hands."""
        Y=rz(yaw)[:2,:2]
        xy=pts[:,:2]@Y.T+pos[:2]
        z=pts[:,2]+pos[2]
        wall=(self.half-np.max(abs(xy[z<.052]-self.center),axis=0)).min() if np.any(z<.052) else .05
        if wall<.0005:return wall,-.05
        other=.04
        for c in src:
            if c.key==b.key or c.top<z.min()-.012:continue
            delta=c.p[:2]-pos[:2]
            if delta@delta>.155**2:continue
            selects=z<c.top+.012
            Y=rz(c.yaw)[:2,:2]
            bounds=abs(Y.T@c.R[:2])@c.size*.5
            dist=np.max(abs((xy[selects]-c.p[:2])@Y)-bounds,axis=1)
            other=min(other,np.minimum(.03,np.max([dist,z[selects]-c.top],axis=0).min()))
        return wall,other
    def options(self,src,needs):
        options=[]
        for b in src:
            if needs[b.color]<=0 or b.R[2,2]<.999 or b.count<38:continue
            # Avoid grabbing through an upper neighbour.
            if any(c.top>b.top+.007 and np.linalg.norm(b.p[:2]-c.p[:2])<.034 for c in src):continue
            for i in range(4):
                gap=round(float(np.clip(1000*b.size[(1+i)%2],26,40)),5)
                yaw=(b.yaw+i*np.pi/2+np.pi)%(2*np.pi)-np.pi
                for extra in [0,.004]:
                    z=max(b.top-.014,b.top-b.size[2]+.017)+extra
                    if z>b.top-.006:continue
                    p=np.r_[b.p[:2],z]
                    wall,other=self.clearance(self.pts[int(np.ceil(gap/2))*2],p,yaw,b,src)
                    if wall<.0017:continue
                    near=min(wall,other)
                    score=1000*min(near,.010)+160*b.top+110*b.size[i%2]-600*extra-abs(yaw+.6)*.7
                    score-=min(.01,b.uncertainty)*1500
                    if other<.0018:score-=15
                    for key,old,angle in self.fail[-5:]:
                        if key==b.key and np.linalg.norm(old-b.p)<.008 and abs(np.cos(yaw-angle))>.97:score-=24
                    options.append((float(score),b,yaw,gap,p,wall,other))
                    if near>=.003:break
        return sorted(options,key=lambda x:-x[0])
    def best(self,src,needs):
        opts=self.options(src,needs)
        if not opts:return None
        score,b,yaw,gap,p,wall,other=opts[0]
        if other<.0005 or score < -10:return None
        print('pick',b.key,b.color,round(yaw,3),gap,p.round(5),np.round([wall,other],4),flush=True)
        return b,Grip(self.lib,gap,yaw),p

    def separate(self,src,needs,attempts):
        """Choose a short inward slide, preferring empty landing and sweep space."""
        options=[]
        for b in src:
            if b.count<28:continue
            others=[c for c in src if b.key!=c.key]
            if any(c.top>b.top+.005 and np.linalg.norm(c.p[:2]-b.p[:2])<.036 for c in others):continue
            n=sum(key==b.key for key in attempts)
            desired=needs[b.color]>0
            # Sample tangents including the long and short edges of this block.
            angles=b.yaw+np.arange(24)*np.pi/12
            dirs=np.column_stack([np.cos(angles),np.sin(angles)])
            length=(.029,.038,.027,.031,.041)[n%5]
            dest=b.p[:2]+dirs*length
            wall=(self.half-abs(dest-self.center)).min(axis=1)
            separation=np.full(len(dirs),.09)
            for c in others:
                if c.top<b.p[2]-.004:continue
                separation=np.minimum(separation,np.linalg.norm(dest-c.p[:2],axis=1))
            scores=900*np.minimum(wall,.060)+1200*np.minimum(separation,.075)
            scores-=3000*np.maximum(.032-wall,0)+3000*np.maximum(.041-separation,0)
            scores+=2*np.cos((angles-b.yaw)*4)+45*desired-9*n-20*(b.key in attempts[-2:])
            scores+=10*(b.R[2,2]<.995)
            scores+=np.cos(angles+2.39*n)*(.5 if not n else 18.)
            j=np.argmax(scores)
            options.append((scores[j],b,dirs[j],length))
        if not options:return None
        _,b,u,length=max(options,key=lambda x:x[0])
        n=attempts.count(b.key)
        p=b.p.copy();p[2]=b.top
        if b.R[2,2]<.999:
            p[:2]+=(b.R[:2]@(b.size*.5*np.sign(b.R[2])))*.70
            p[2]-=.0015
        else:
            p[:2]-=(.004,.007,-.001,.005,.002)[n%5]*u
        limit=self.half-.012
        p[:2]=self.center+(p[:2]-self.center).clip(-limit,limit)
        attempts.append(b.key)
        delta=np.r_[length*u,0.]
        print('slide',b.key,p.round(5),delta.round(4),flush=True)
        return p,delta,(-.5,-1.85,.94,-.18,1.86)[n%5]
