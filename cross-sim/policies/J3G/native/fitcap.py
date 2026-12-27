"""Register two horizontal pairs of cap faces in sensor world coordinates."""
import numpy as np
from robot import rz

def locate(points,size,support):
    centre=np.asarray(support)
    p=np.asarray(points,float)-centre
    keep=(np.abs(p[:,:2]).max(axis=1)<.06)&(p[:,2]>.050)&(p[:,2]<.107)
    xy=p[keep & (p[:,2]<.101),:2]
    if len(xy)<120:
        return None
    sample=xy[::max(len(xy)//750,1)]
    angles=np.radians(np.arange(-28.,29.,1))
    basis=np.stack((np.cos(angles),np.sin(angles)))
    x=sample@basis
    y=sample@np.stack((-basis[1],basis[0]))
    s=np.array(size[:2])*.5
    # Symmetric enclosure estimate, then refine against the individual side planes.
    lo=np.stack((x.min(0),y.min(0)),1)
    hi=np.stack((x.max(0),y.max(0)),1)
    mid=(lo+hi)*.5
    dist=np.maximum(abs(x-mid[:,0])-s[0],abs(y-mid[:,1])-s[1])
    i=np.minimum(abs(dist),.004).mean(0).argmin()
    a=angles[i]
    t=rz(a)[:2,:2]@mid[i]
    xy=xy[::max(len(xy)//3000,1)]
    for j in range(8):
        R=rz(a)[:2,:2]
        u=(xy-t)@R
        ds=abs(u)-s
        ok=ds[:,0]>ds[:,1]
        jac=np.empty((len(u),3))
        jac[:,:2]=-R.T[(~ok).astype(int)]
        jac[:,2]=np.where(ok,u[:,1],-u[:,0])
        err=np.where(ok,u[:,0]-np.copysign(s[0],u[:,0]),u[:,1]-np.copysign(s[1],u[:,1]))
        w=1/(1+(err/(.002 if j<3 else .0014))**2)
        J=jac.T*w
        dt=np.linalg.solve(J@jac+1e-10*np.eye(3),J@err)
        t-=dt[:2]
        a-=dt[2]
    if abs(a)>.49 or abs(t).max()>.012 or np.median(abs(err))>.0016:
        return None
    return centre+np.r_[t,0],a
