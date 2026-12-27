"""Plan one operation in the source bin before taking a new exposure."""
from dataclasses import dataclass
import numpy as np
from vision import axes, locate, pi, Block

# Outer envelopes measured in the open hand, y relative to contact face.
THUMB=np.array([[15,17],[9,43],[5,47],[-24,41],[-27,36],[-25,26],
                [-12,7],[0,3],[8,5]])
PAIR=np.array([[19,7],[19,26],[16,29],[-16,29],[-19,26],[-19,7],[-12,3],[12,3]])

@dataclass
class Plan:
    kind:str
    block:Block
    yaw:float
    width:float
    start:np.ndarray
    end:np.ndarray|None
    value:float

def wrap(t):
    return (t+pi)%(2*pi)-pi

def margins(b,yaw,w,z,bin,cloud):
    U=axes(yaw)
    # Test the whole descending hand against all four lips.
    a=THUMB.astype(float)
    f=PAIR.astype(float)
    d=bin[4]+bin[5]-z
    if d<32:
        a[:,1]=np.minimum(a[:,1],max(19,20+.84*d))
        a[:,0]=np.maximum(a[:,0],min(-14,-11-.53*d))
        f[:,1]=np.minimum(f[:,1],max(17,18+.38*d))
    a[:,1]=-a[:,1]-w/2
    f[:,1]+=w/2
    edge=(bin[2:4]/2-abs(np.vstack((a,f))@U.T+(b.xy-bin[:2]))).min() if d>-2 else 20
    # Extra samples representing the top of any adjacent block are
    # already included in cloud. Approximate swept volume in grip frame.
    p=(cloud[:,:2]-b.xy)@U
    x,y=p.T
    h=cloud[:,2]-z
    outside=(abs(x)>((b.l if b.w==w else b.w)/2+2)) | (abs(y)>w/2+2) | (h>b.z-z+3)
    if np.any(outside & (abs(x)<14)&(abs(y)<w/2+1)&(h>b.z-z+3)):
        return edge,-50
    near=outside&(h>-1)
    if not near.any():return edge,20.
    x=x[near];y=y[near];h=h[near]
    # Signed clearance, using depth-dependent swept cross sections.
    v=np.where(y<0,np.minimum(49,20+.86*h),np.minimum(30,18+.40*h))
    lo=np.where(y<0,np.maximum(-27,-11-.5*h),-19)
    hi=np.where(y<0,15,19)
    gap=np.maximum(np.maximum(lo-x,x-hi),np.maximum(1-abs(y)+w/2,abs(y)-w/2-v))
    return edge,gap.min()

def plan(clouds,size,bin,want,misses):
    blocks=locate(clouds,size,bin[4])
    cloud=np.vstack(list(clouds.values()))
    picks=[]
    moves=[]
    for b in blocks:
        target=b.color in want
        local=cloud[(abs(cloud[:,:2]-b.xy)<84).all(1)]
        above=(local[:,2]>b.z+3)&(np.linalg.norm(local[:,:2]-b.xy,axis=1)<17)
        if above.sum()>4:continue
        failures=sum(np.linalg.norm(b.xy-p)<14 for p in misses)
        stacked=b.z>bin[4]+max(size)+4
        if target:
            z=b.z-min(21,b.h-5) if stacked else bin[4]+5.2+max(0,b.h-29)*.4
            for j in range(4):
                w=b.l if j%2 else b.w
                yaw=wrap(b.t+j*pi/2)
                edge,free=margins(b,yaw,w,z,bin,local)
                if edge<.4 or free<-3:continue
                value=(min(8,edge)*.35+min(9,free)*.55+min(0,free)*4
                       + b.score*6+stacked*8-.55*abs(yaw)-(w==b.l)*.7-12*failures)
                picks.append(Plan('pick',b,yaw,w,np.r_[b.xy,z],None,value))
        # Press slightly behind centre to compensate the overturning moment.
        if stacked:continue
        other=local[np.linalg.norm(local[:,:2]-b.xy,axis=1)>25]
        for j in range(16):
            theta=j*pi/8
            u=axes(theta)[:,0]
            goal=b.xy+u*37
            wall=min(bin[2:4]/2-abs(goal-bin[:2]))
            if wall<24:continue
            sep=np.linalg.norm(other[:,:2]-goal,axis=1).min(initial=45)
            val=(min(wall,63)*.24+min(40,sep)*.46+min(sep-24,0)*1.4+target*12
                 -failures*4+b.score*3)
            yaw=(theta+pi/2)%pi-pi/2
            offset=7 if b.h<35 else 9.0
            # Near a wall keep the press in bounds while pulling inwards.
            # A shorter lever arm is preferable to moving along the wall.
            room=bin[2:4]/2-11.5
            pin=bin[:2]+np.clip(b.xy-u*offset-bin[:2],-room,room)
            moves.append(Plan('drag',b,yaw,0,np.r_[pin,b.z],np.r_[pin+u*37,b.z],val))
    if picks and max(p.value for p in picks)>3:
        return max(picks,key=lambda p:p.value)
    if moves:
        # Prefer a destination that actually makes a grasp accessible.
        for a in sorted(moves,key=lambda x:-x.value)[:12]:
            b=a.block
            if b.color not in want:continue
            goal=b.xy+.82*(a.end-a.start)[:2]
            obs=cloud[np.linalg.norm(cloud[:,:2]-b.xy,axis=1)>26]
            trial=Block(b.color,goal,b.z,b.l,b.w,b.h,b.t,b.score)
            for j in range(4):
                w=b.l if j%2 else b.w
                e,f=margins(trial,b.t+j*pi/2,w,bin[4]+5,bin,obs)
                if e>2 and f>-.5:
                    a.value+=10+min(4,e,f)
                    break
        return max(moves,key=lambda p:p.value)
    if picks:return max(picks,key=lambda p:p.value)
    return None

def unjam(clouds,bin,attempt):
    """Dislodge an inclined or bridging part with one finger at its upper edge."""
    cloud=np.vstack(list(clouds.values()))
    if len(cloud)<50:return
    peak=np.percentile(cloud[:,2],99.5)
    high=cloud[cloud[:,2]>peak-5]
    if len(high)<4:return
    top=high[attempt*17%len(high),:2]
    top=high[np.linalg.norm(high[:,:2]-top,axis=1)<33,:2].mean(0)
    z=max(18,peak-17)
    rest=cloud[cloud[:,2]>z-2,:2]
    candidates=[]
    for i in range(16):
        a=i*pi/8
        u=axes(a)[:,0]
        start=top-u*42
        end=top+u*23
        if (bin[2:4]/2-abs(start-bin[:2])).min()<15:continue
        room=(bin[2:4]/2-abs(end-bin[:2])).min()
        if room<21:continue
        gap=np.linalg.norm(rest-start,axis=1).min(initial=30)
        if gap<13:continue
        yaw=(a+pi/2)%pi-pi/2
        score=gap+.5*min(room,60)+12*np.cos(a+attempt*2)
        candidates.append(Plan('sweep',Block('any',top,peak,0,0,0,0,0),yaw,0,
                               np.r_[start,z],np.r_[end,z],score))
    if candidates:return max(candidates,key=lambda x:x.value)

def edge_move(clouds,bin,attempt):
    """Pull at the high edge of a leaning part when no side entry fits."""
    cloud=np.vstack(list(clouds.values()))
    if len(cloud)<70:return
    peak=np.percentile(cloud[:,2],99.6)
    if peak<29 or peak>58:return
    high=cloud[cloud[:,2]>peak-4,:2]
    if len(high)<6:return
    top=high[attempt*11%len(high)]
    top=high[np.linalg.norm(high-top,axis=1)<23].mean(0)
    offset=top-bin[:2]
    if (bin[2:4]/2-abs(offset)).min()>46:return
    start=bin[:2]+np.clip(offset,15-bin[2:4]/2,bin[2:4]/2-15)
    yaw=np.arctan2(-offset[1],-offset[0])+.37*(attempt%3-1)
    end=start+axes(yaw)[:,0]*37
    return Plan('drag',Block('any',top,peak,0,0,0,0,0),(yaw+pi/2)%pi-pi/2,0,
                np.r_[start,peak-1],np.r_[end,peak-1],0)
