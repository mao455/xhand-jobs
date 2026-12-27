import numpy as np
def points(rgb,z,cal):
    r=rgb[...,0].astype(np.int16)
    b=rgb[...,2].astype(np.int16)
    j,v,u=np.where((abs(r-b)>100)&(z>0))
    d=z[j,v,u].astype(float)*1000.
    ray=np.column_stack(((u-cal['cx'])/cal['fx'],(v-cal['cy'])/cal['fy'],np.ones(len(u))))
    eye=np.array(cal['eyes_m'])*1000
    mat=np.array(cal['R_world_to_camera'])
    xyz=eye[j]+np.einsum('ij,ijk->ik',ray,mat[j])*d[:,None]
    r,b=r[j,v,u],b[j,v,u]
    return np.column_stack((xyz,b>r,np.maximum(r,b)>=217))

from scipy import ndimage as ndi
from dataclasses import dataclass
from math import cos,sin,pi

@dataclass
class Block:
    xy: np.ndarray
    top: float
    dims: np.ndarray
    yaw: float
    color: int
    score: float
    @property
    def low(self):
        return self.top-self.dims[2]

def rot(a):
    c,s=cos(a),sin(a)
    return np.array([[c,-s],[s,c]])

def centers(xy):
    # Locate local maxima of interior thickness on the illuminated horizontal faces.
    off=np.floor(xy.min(0))-8
    u,v=np.rint(xy-off).astype(int).T
    image=np.zeros((u.max()+9,v.max()+9))
    image[u,v]=1
    dist=ndi.distance_transform_edt(ndi.gaussian_filter(image,1.65)>.032)
    w=ndi.gaussian_filter(np.minimum(dist,16.),2.)
    p=np.transpose(np.where((w==ndi.maximum_filter(w,23))&(w>7)))
    return p+off

def fit(pt,c,top,dims):
    # Vote with vertical sides. For each axis estimate origin with two parallel
    # planes of known separation and use horizontal inliers to resolve ties.
    xy=pt[:,:2]-c
    z=pt[:,2]
    near=(np.sum(xy**2,axis=1)<32**2)
    lid=xy[near&(abs(z-top)<1.4)&(pt[:,4]>0)]
    if len(lid)<55:return None
    best=None
    for dim in dims:
        wall=xy[near&(z<top+.6)&(z>top-dim[2]-.7)&(pt[:,4]<1)]
        if len(wall)<12:continue
        angles=np.arange(0,180,3)*pi/180
        for refine in [False,True]:
            axes=np.array([np.cos(angles),np.sin(angles)])
            axes=np.column_stack((axes,np.array([-axes[1],axes[0]])))
            p=axes.T@wall.T
            t=axes.T@lid.T
            h=np.repeat(dim[:2]/2,len(angles))[:,None]
            # 0.5mm histogram of possible centres (perpendicular to each plane)
            offset=np.arange(len(h))[:,None]*65
            def hist(v):
                idx=np.clip((v*2+32.5).astype(np.int32),0,64)+offset
                a=np.bincount(idx.ravel(),minlength=len(h)*65).reshape(len(h),65)
                return a.astype(float)
            S=hist(p-np.copysign(h,p))
            H=hist(t-h).cumsum(1)+len(lid)-hist(t+h).cumsum(1)
            scores=ndi.gaussian_filter1d(S,1.45,axis=1)*4+.52*ndi.gaussian_filter1d(H,1.,axis=1)
            scores-=.32*(np.arange(65)*.5-16)**2
            k=scores[:,14:51].argmax(1)+14
            W=scores[np.arange(len(h)),k]
            W=W[:len(angles)]+W[len(angles):]
            b=W.argmax()
            theta=angles[b]
            if not refine:angles=theta+np.arange(-5,6)*pi/360
        R=rot(theta)
        center=c+R@(k[[b,b+len(angles)]]*.5-15.9)
        if best is None or best[0]<W[b]:
            best=W[b],center,theta,dim
    if best is None:return None
    _,center,theta,dim=best
    R=rot(theta)
    residual=np.max(abs((pt[:,:2]-center)@R)-dim[:2]/2,axis=1)
    face=(residual<1)&(abs(z-top)<1.45)&(pt[:,4]>0)
    count=face.sum()
    cover=count/np.prod(dim[:2])
    if cover<.116:return None
    supp=(z>top-dim[2])&(z<top)&(pt[:,4]==0)
    quality=np.mean(abs(residual[supp&(abs(residual)<2)])<1.1) if supp.any() else .3
    return Block(center,top,dim,theta,int(pt[0,3]),cover*quality)

def detect(cloud,size):
    # Millimetres internally. A block can land on any of its six faces.
    blocks=[]
    for col in range(2):
        pt=cloud[cloud[:,3]==col]
        lids=pt[pt[:,4]==1]
        heights=np.rint(lids[:,2]*.5)*2
        for z in np.unique(heights):
            sel=lids[heights==z,:2]
            if len(sel)<55:continue
            dims=[]
            for h in np.unique(size):
                if abs(z-6-h)<.1 or min(abs(z-6-h-size))<.1:
                    dim=np.roll(size,-1-np.argmin(abs(size-h)))
                    if dim[0]<dim[1]:dim=dim[[1,0,2]]
                    dims.append(dim)
            if not dims:continue
            for c in centers(sel):
                b=fit(pt,c,z,dims)
                if b:blocks.append(b)
    found=[]
    for b in sorted(blocks,key=lambda b:-b.score):
        if not any(np.linalg.norm(b.xy-a.xy)<22 and abs(b.top-a.top)<15 for a in found):
            found.append(b)
    return found
