import numpy as np
from math import pi
from vision import rot
from dataclasses import dataclass
from scipy.spatial.distance import cdist

@dataclass
class Pick:
    block: object
    xy: np.ndarray
    yaw: float
    width: float
    height: float
    wall: float
    space: float
    score: float=0

def residual_points(cloud,blocks):
    """Keep points on oblique or partially occluded objects, even without a fit."""
    pt=cloud
    for b in blocks:
        overlap=np.all(abs((pt[:,:2]-b.xy)@rot(b.yaw))<b.dims[:2]/2+2.3,axis=1)
        overlap &= (pt[:,2]<b.top+1.6)&(pt[:,2]>b.low-1.6)&(pt[:,3]==b.color)
        pt=pt[~overlap]
    return pt


def choices(blocks,cloud,bin,fail):
    out=[]
    unknown=residual_points(cloud,blocks)
    # Approximate the swept pads by horizontal discs at several heights.
    # Coordinates relative to a 38 mm opening, palm 128 mm above top.
    discs=np.array([
        [1,-30,-17,10],[-1,-32,-10,13],[-3,-35,-4,14],[-5,-38,1,15],
        [2,-32,-6,13],[0,-34,0,14],[-8,-41,6,15],[-10,-44,14,15],
        [-9,-45,22,16],[-15,-46,30,15],
        *[[x,y,z,r] for x in [-9.8,10.2] for y,z,r in [
            (28,-16,7),(28,-11,9),(32,-8,8),(35,-3,8),(36,2,8),(38,10,8),
            (41,15,8),(44,20,8),(46,27,8)]]
    ])
    for b in blocks:
        opts=[]
        for j in range(4):
            a=(b.yaw+j*pi/2+pi)%(2*pi)-pi
            w=b.dims[1-j%2]
            opts.append((a,w))
        pos=np.array([b.xy for a,w in opts])
        mats=np.array([rot(a) for a,w in opts])
        widths=np.array([w for a,w in opts])
        pts=np.broadcast_to(discs[:,:2],(len(pos),len(discs),2)).copy()
        pts[:,:,1]+=np.sign(pts[:,:,1])*(widths[:,None]-32)/2
        xy=pos[:,None,:]+pts@mats.transpose(0,2,1)
        def mask(z):
            return np.where(discs[:,2]<z-b.top,discs[:,3],-100)
        wall=np.min(np.min(bin[2:4]/2-abs(xy-bin[:2]),axis=-1)-mask(bin[4]+bin[5]),axis=-1)
        space=np.full(len(opts),50.)
        for o in blocks:
            if o is b:continue
            delta=abs((xy-o.xy)@rot(o.yaw))-o.dims[:2]/2
            dist=np.sqrt((np.maximum(delta,0)**2).sum(2))+np.minimum(np.max(delta,axis=2),0)
            space=np.minimum(space,np.min(dist-mask(o.top),axis=1))
            if o.low>=b.top-3 and np.linalg.norm(o.xy-b.xy)<43:space-=65
        # The upper surfaces of leaning blocks can sit directly in the
        # descending path without forming a horizontal rectangle.
        pt=unknown[(unknown[:,2]>b.top-23)&(np.sum((unknown[:,:2]-b.xy)**2,axis=1)<83**2)]
        if len(pt):
            dist=cdist(xy.reshape(-1,2),pt[:,:2]).reshape(len(opts),len(discs),-1)
            gap=dist-np.where(pt[:,2]>b.top+discs[:,2,None]-3,discs[:,3,None]+1.,-100.)
            space=np.minimum(space,gap.min(axis=(1,2)))
            above=pt[pt[:,2]>b.top+3.]
            if np.sum((abs((above[:,:2]-b.xy)@rot(b.yaw))<b.dims[:2]/2).all(1))>6:
                space-=60
        for i,(a,w) in enumerate(opts):
            opt=Pick(b,pos[i],a,w,b.top+127.,wall[i],space[i])
            score=min(space[i],11)*1.3+min(wall[i],11)*.45+min(0.,wall[i]-1)*4
            score+=min(0.,space[i])*1.1-1.6*abs(a)+.22*(b.top-34)-.24*(w-28)
            score+=min(0,b.score-.25)*60
            for p in fail:
                if np.linalg.norm(p.xy-opt.xy)<13:
                    score-=4+24*(abs(np.sin((a-p.yaw)/2))<.2)
            opt.score=score
            out.append(opt)
    return sorted(out,key=lambda p:-p.score)
