from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from robot import DOWN,rx,rz,Robot,PALM
ROOT=Path(__file__).resolve().parent

def model(extra=''):
    xml=(ROOT/'bundle/hand.xml').read_text().replace('file="assets/',f'file="{ROOT}/assets/')
    return mj.MjModel.from_xml_string(xml.replace('</worldbody>',extra+'</worldbody>'))

class Arm(Robot):
    def __init__(self,extra=''):
        self.m=model(extra)
        self.d=mj.MjData(self.m)
        self.idx=self.m.body(PALM).id
        self.lo,self.hi=self.m.jnt_range[:19].T
        self.j=np.empty((6,self.m.nv))
    def palm(self,q):
        d=self.d
        d.qpos[:len(q)]=q
        mj.mj_kinematics(self.m,d)
        return d.xpos[self.idx],d.xmat[self.idx].reshape(3,3)

TABLE=np.load(ROOT/'bundle/pinch.npy')

class Pinch:
    def __init__(self,w,angle,force=3.5):
        a=TABLE[min(7,max(0,round((w-.026)*500)))]
        self.R=rz(angle)@rx(a[0])@DOWN
        self.offset=rz(angle)@a[1:4]
        self.pre=a[4:16]
        self.contact=a[16:28]
        self.grip=self.contact+force*a[28:]
        self.angle=angle
    def tcp(self,arm,q):
        p,R=arm.palm(q[:7])
        return p+R@(self.R.T@self.offset)
    def solve(self,arm,p,q):
        return arm.ik(p-self.offset,self.R,q)
    def seed(self,arm,p):
        q=arm.home()
        q[6]-=self.angle
        return self.solve(arm,p,q)

def smooth(x):
    return x*x*(3-2*x)

def interp(q1,q2,n):
    return q1+smooth(np.arange(1,n+1)/n)[:,None]*(q2-q1)

def line(arm,grasp,p1,p2,q,n):
    seq=[]
    for p in interp(np.array(p1),np.array(p2),n):
        q=grasp.solve(arm,p,q)
        seq.append(q)
    return np.array(seq)

def station(order):
    """Make a local copy of the known work surfaces and shape proxies."""
    parts=[]
    def box(p,dim):
        coords=' '.join(map(str,p))
        half=' '.join(str(u/2) for u in dim)
        parts.append(f'<geom type="box" pos="{coords}" size="{half}" class="hard" density="610"/>')
    for x,y,l,w,z,h in order['bins'].values():
        box([x,y,z/2],[l+.01,w+.01,z])
        for sign in [-1,1]:
            box([x+sign*(l+.005)/2,y,z+h/2],[.005,w,h])
            box([x,y+sign*(w+.005)/2,z+h/2],[l+.01,.005,h])
    for item in order['drawings']:
        parts.append('<body><freejoint/>')
        box([0]*3,item[0][1])
        parts.append('</body>')
    return Arm(''.join(parts))

class Tip(Pinch):
    def __init__(self,angle):
        self.angle=angle
        self.R=rz(angle)@rx(-.45)@DOWN
        self.offset=rz(angle)@np.array([-.004,.08148,-.14888])
        self.pre=np.array([1.5,-.6,1.8,0,.01,.01,1.12,.46,.01,.01,.01,.01])
