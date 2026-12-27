"""Fit cuboids from local surface normals and known stock sizes."""
import itertools
import numpy as np
from dataclasses import dataclass

def unit(v):
    return v/max(1e-12,np.linalg.norm(v))

def crossing(A,B):
    angles=np.linspace(-np.pi/4,np.pi/4,181)
    c,s=np.cos(angles),np.sin(angles)
    u=np.ptp(A[:,None]*c+B[:,None]*s,axis=0)
    v=np.ptp(B[:,None]*c-A[:,None]*s,axis=0)
    i=(u*v).argmin()
    return c[i],s[i]

def axes(p,n):
    candidates=[]
    # Adjacent pixels on one face are coplanar, edges produce outliers.
    for _ in range(2):
        if len(n)<3:break
        v=n[::len(n)//32+1]
        dot=np.abs(n@v.T)
        j=(dot>.99995).sum(0).argmax()
        sel=dot[:,j]>.99995
        if sel.sum()<3:break
        a=unit(np.median(n[sel]*np.sign(n[sel]@v[j])[:,None],axis=0))
        candidates.append(a)
        n=n[np.abs(n@a)<.01]
    a=candidates[0] if candidates else np.array([0,0,1.])
    if len(candidates)==2:
        b=candidates[1]
    else:
        b=unit(np.cross(a,np.eye(3)[np.argmin(abs(a))]))
        d=np.cross(a,b)
        c,s=crossing(p@b,p@d)
        b=b*c+d*s
    d=unit(np.cross(a,b))
    U=np.stack((a,np.cross(d,a),d))
    z=U[np.argmax(abs(U[:,2]))]
    z=z if z[2]>0 else -z
    if z[2]>.999998:z=np.array([0.,0.,1.])
    x=unit(np.cross(U[np.argmin(abs(U@z)+np.array([0,.01,.02]))],z))
    return np.column_stack([x,np.cross(z,x),z])

@dataclass
class Block:
    key:int
    color:str
    p:np.ndarray
    R:np.ndarray
    size:np.ndarray
    uncertainty:float
    count:int
    @property
    def top(self):
        return self.p[2]+abs(self.R[2])@self.size*.5
    @property
    def yaw(self):
        return np.arctan2(self.R[1,0],self.R[0,0])

def fit_box(key,color,p,n,choices):
    R=axes(p,n)
    u=p@R
    lo,hi=u.min(0),u.max(0)
    width=hi-lo
    # Dense samples exactly on a support plane pin its offset even under occlusion.
    support_lo=((u-lo)<.000012).sum(0)>=max(6,.02*len(p))
    support_hi=((hi-u)<.000012).sum(0)>=max(6,.02*len(p))
    miss=choices-width
    loss=np.sum(np.abs(miss)+9*np.maximum(-miss-.000025,0)
                +5*np.abs(miss)*(support_lo&support_hi),axis=1)
    if abs(R[2,2])>.99999 and hi[2]<.048:
        loss+=np.abs(hi[2]-.006-choices[:,2])*6
    k=loss.argmin()
    size=choices[k]
    margin=miss[k]
    mid=(lo+hi)*.5
    center=mid+.5*margin*(support_lo.astype(float)-support_hi.astype(float))
    uncert=max(np.max(np.where(support_lo|support_hi,0,margin))*.5,-margin.min(),0.)
    return Block(int(key),color,R@center,R,size,uncert,len(p))

class Scanner:
    def __init__(self,o):
        cal=o['calib']
        self.eyes=np.array(cal['eyes_m'])
        v,u=np.indices((cal['height'],cal['width']))
        d=np.stack([(u-cal['cx'])/cal['fx'],(v-cal['cy'])/cal['fy'],np.ones_like(v)],axis=2)
        self.rays=np.stack([d@R for R in np.array(cal['R_world_to_camera'])])
        size=o['order']['drawings'][0][0][1]
        self.choices=np.array(list(itertools.permutations(size)))
    def scan(self,o):
        rgb=o['rgb']
        mask=o['mask']
        z=o['ideal']
        colors=rgb[...,0].astype(np.int16)-rgb[...,2]
        a,v,u=np.where((abs(colors)>55)&(mask>0)&(z>0))
        ids=mask[a,v,u]
        p=self.eyes[a]+z[a,v,u,None]*self.rays[a,v,u]
        du=np.minimum(u+1,mask.shape[2]-1)
        dv=np.minimum(v+1,mask.shape[1]-1)
        x=z[a,v,du,None]*self.rays[a,v,du]+self.eyes[a]-p
        y=z[a,dv,u,None]*self.rays[a,dv,u]+self.eyes[a]-p
        n=np.cross(x,y)
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-12)
        ok=(mask[a,v,du]==ids)&(mask[a,dv,u]==ids)
        blocks=[]
        for key in np.unique(ids):
            i=ids==key
            if i.sum()<6:continue
            color='red' if colors[a[i],v[i],u[i]].mean()>0 else 'blue'
            blocks.append(fit_box(key,color,p[i],n[i&ok],self.choices))
        return blocks
