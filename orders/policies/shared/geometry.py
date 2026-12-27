"""Optional geometric utilities. The parallel plane helper is purely kinematic."""
import numpy as np
from robot import Robot,rz,rx,DOWN

def bbox(points):
    """Robust upright oriented bounding box, return center, dimensions, yaw (mod pi/2)."""
    p=np.asarray(points,dtype='d')
    angles=np.linspace(-np.pi/4,np.pi/4,181)
    vec=np.array([np.cos(angles),np.sin(angles)])
    xy=p[::max(1,len(p)//1700),:2]
    proj=xy@vec
    ortho=xy@np.stack((-vec[1],vec[0]))
    area=(proj.max(0)-proj.min(0))*(ortho.max(0)-ortho.min(0))
    yaw=angles[area.argmin()]
    R=rz(yaw)
    lo,hi=np.quantile(p@R,[.002,.998],axis=0)
    return R@((lo+hi)/2),hi-lo,yaw

def planes(robot, gap, center_x=.006, pitch=-.12, thumb0=1.67, distal=1.67, spacing=.010):
    """Top grasp frame (R, palm-to-contact-centre in world axes, pre, contact, dQ_per_N).
    Nominal parallel vertical faces at ±gap/2 on y. x is along the row of fingers.
    No object simulation. Uses support points of the hand meshes. Middle/ring oppose
    thumb. The other fingers are flexed less. Rotation about world z is up to caller.
    dQ_per_N approximates a static normal preload under joint servo stiffness.
    """
    r=robot
    m,d=r.m,r.d
    R=rx(pitch)@DOWN
    q=r.home()
    q[7:]=[thumb0,.10,1.62,0,.55,.54,1.,distal-pitch-1.,.94,distal-pitch-.94,.5,.6]
    q[:7]=r.ik([.43,-.19,.28],R,q)
    g=[m.geom('right_hand_'+a).id for a in ['thumb_rota_link2','mid_link2','ring_link2']]
    meshes=[m.geom_dataid[i] for i in g]
    vertices=[m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]].astype(float) for i in meshes]
    def pts():
        d.qpos[:]=q
        import mujoco as mj
        mj.mj_fwdPosition(m,d)
        out=[]
        for i,v,n in zip(g,vertices,[1,-1,-1]):
            U=d.geom_xmat[i].reshape(3,3)
            out.append(U@v[(n*(v@U[1])).argmax()]+d.geom_xpos[i]-d.xpos[r.idx])
        return np.array(out)
    def fit(w):
        for _ in range(5):
            p=pts()
            move=p[1:,1]-p[0,1]-w
            dq=np.clip(move/.052,-.18,.18)
            q[[13,15]]+=dq
            q[[14,16]]-=dq
        return q[7:].copy()
    cont=fit(gap)
    p=pts()
    offset=np.array([center_x,p[0,1]+gap/2,p[:,2].mean()])
    dq=np.zeros(12)
    for xyz,indices,weight in zip(p,[[7,8,9],[13,14],[15,16]],[1.,-.5,-.5]):
        for i in indices:
            dq[i-7]=weight*np.cross(d.xaxis[i],xyz+d.xpos[r.idx]-d.xanchor[i])[1]/m.actuator_gainprm[i,0]
    q[8]-=spacing/.067
    pre=fit(gap+2*spacing)
    return R,offset,pre,cont,dq
