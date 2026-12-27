"""Locate free top faces in registered, colour-labelled depth samples (mm)."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from dataclasses import dataclass
from math import sin,cos,pi

def axes(a):
    return np.array([[cos(a),-sin(a)],[sin(a),cos(a)]])

@dataclass
class Block:
    color: str
    xy: np.ndarray
    z: float  # height of top
    l: float
    w: float
    h: float
    t: float
    score: float

def peaks(xy):
    low=xy.min(0)
    ij=np.rint((xy-low)/2).astype(int)+12
    data=np.zeros(ij.max(0)+13)
    np.add.at(data,tuple(ij.T),1)
    a=gaussian_filter(data,3.5)
    maxima=np.argwhere((a==maximum_filter(a,size=13)) & (a>.50))
    return low+2*(maxima-12)

# Match a pair of perpendicular side faces by their offsets, even when
# interrupted by another block or appearing in only one view.
A=np.arange(0,pi,pi/60)
C=np.cos(A)
S=np.sin(A)
def estimate(xy,top,side,l,w):
    q=side-xy
    q=q[(q*q).sum(axis=1)<27**2]
    if len(q)<30:return
    x=q[:,0,None]*C+q[:,1,None]*S
    y=q[:,1,None]*C-q[:,0,None]*S
    def offsets(x,y,a,b):
        v=x-np.sign(x)*a
        ok=(abs(v)<8)&(abs(y)<b+3)
        ids=np.rint(v).astype(int)+9+np.arange(len(A))*19
        h=np.bincount(ids[ok],minlength=len(A)*19).reshape(len(A),19)
        hist=h[:,:-2]+2*h[:,1:-1]+h[:,2:]
        hist=hist/(1+.012*np.arange(-8,9)**2)
        return hist.max(1),hist.argmax(1)-8
    sx,dx=offsets(x,y,l/2,w/2)
    sy,dy=offsets(y,x,w/2,l/2)
    # Constrain the one-face ambiguity with the observed top footprint.
    q=top[::2]-xy
    q=q[(q*q).sum(1)<28**2]
    u=abs(q[:,0,None]*C+q[:,1,None]*S-dx)
    v=abs(q[:,1,None]*C-q[:,0,None]*S-dy)
    inside=((u<l/2+1)&(v<w/2+1)).sum(0)
    i=(sx+sy+.45*np.minimum(sx,sy)+1.9*inside).argmax()
    t=A[i]
    pos=xy+axes(t)@[dx[i],dy[i]]
    q=side[(abs(side-pos)<32).all(1)]
    for radius in [2.5,1.55,1.15]:
        U=axes(t)
        u,v=((q-pos)@U).T
        rows=[]
        for j,(r,s,a,b) in enumerate([(u,v,l/2,w/2),(v,u,w/2,l/2)]):
            dr=r-a*np.sign(r)
            use=(abs(dr)<radius)&(abs(s)<b-.7)
            G=np.zeros((use.sum(),4))
            G[:,j]=1
            G[:,2]=s[use]*(2*j-1)
            G[:,3]=dr[use]
            rows.append(G)
        G=np.vstack(rows)
        step=np.linalg.solve(G[:,:3].T@G[:,:3]+np.diag([3,3,500]),G[:,:3].T@G[:,3])
        pos+=U@step[:2]
        t+=step[2]
    # For near edge-on faces use the two ends of the top surface.
    U=axes(t)
    u,v=((top-pos)@U).T
    for j,(r,s,a,b) in enumerate([(u,v,l/2,w/2),(v,u,w/2,l/2)]):
        if len(rows[j])>=22:continue
        vals=r[(abs(s)<b-.8)&(abs(r)<a+6)]
        if len(vals)>20:
            low,high=np.percentile(vals,[1,99])
            if abs(high-low-2*a)<3:pos+=U[:,j]*(low+high)*.5
    u,v=(abs((top-pos)@axes(t))).T
    near=(u<l/2+.8)&(v<w/2+.8)
    n=near.sum()
    if n<80:return
    support=min(1,n/(l*w*.29))
    fit=sum(min(1,len(a)/70) for a in rows)
    ratio=n/max(1,((u<l/2+2.5)&(v<w/2+2.5)).sum())
    return pos,t,support+fit*.3+ratio*.5

def locate(clouds,size,floor=6):
    sizes={}
    for j,h in enumerate(size):
        l,w=sorted(np.delete(size,j),reverse=True)
        for dz in [0,*size]:
            sizes.setdefault(floor+h+dz,set()).add((l,w,h))
    out=[]
    for z,shapes in sorted(sizes.items(),reverse=True):
        for color,p in clouds.items():
            if len(p)<60:continue
            top=p[abs(p[:,2]-z)<1.05,:2]
            if len(top)<80:continue
            side=p[(p[:,2]<z-2)&(p[:,2]>z-23),:2]
            for xy in peaks(top):
                if any(np.linalg.norm(b.xy-xy)<20 for b in out):continue
                fits=[]
                for l,w,h in sorted(shapes):
                    est=estimate(xy,top,side,l,w)
                    if est is None:continue
                    pos,t,sc=est
                    # A partially visible underlayer is not a target.
                    if any(np.linalg.norm(b.xy-pos)<24 for b in out):continue
                    fits.append(Block(color,pos,z,l,w,h,t,sc))
                if fits:out.append(max(fits,key=lambda b:b.score))
    return out
