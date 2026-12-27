"""Use cubic joint paths and sampled straight tool paths with smooth time scaling."""
import numpy as np
from scipy.interpolate import CubicSpline
from pathlib import Path
from robot import rx,rz,DOWN
from reach import Arm

class Grip:
    """Three-pad opposition with joint offsets per newton of static load."""
    def __init__(self,lib,gap,ang,force=2.8):
        lo = int(gap//2)*2
        g = lib['gr'+str(lo)]
        if gap > lo:
            g = g + (lib['gr'+str(lo+2)]-g)*((gap-lo)/2)
        self.rot=rz(ang)
        self.off=self.rot@g[1:4]
        self.R=self.rot@rx(g[0])@DOWN
        self.nom=g[4:16]
        self.dq=g[16:]
        self.close=self.nom+force*self.dq
        self.pre=self.nom-self.dq*np.array([4.3]*3+[9.]*9)
        self.release=self.nom-self.dq*np.array([10]*3+[20.]*9)
        self.yaw=ang
    def tcp(self,r,q):
        p,R=r.fk(q)
        return p+R@self.R.T@self.off

def library():
    with np.load(Path(__file__).resolve().parent/'bundle/grips.npz') as f:
        return dict(f)
def smooth(t):
    return t*t*(3-2*t)
class PathPlan:
    def __init__(self,arm,q):
        self.arm=arm
        self.q=q.copy()
        self.seq=[]
        self.vel=np.r_[np.full(7,2.24),np.full(12,3.3)]
    def segment(self,phase,seconds,fun):
        n=max(1,int(np.ceil(60*seconds)))
        while True:
            t=smooth(np.linspace(0,1,n+1))
            qs=fun(t)
            k=np.max(abs(np.diff(qs,axis=0))*60/self.vel)
            if k<1.0001:break
            n=int(np.ceil(k*n))
        self.seq.extend((q,phase) for q in qs[1:])
        self.q=qs[-1].copy()
    def joint(self,phase,seconds,q):
        start=self.q
        self.segment(phase,seconds,lambda t:start+(q-start)*t[:,None])
    def hand(self,phase,seconds,h):
        self.joint(phase,seconds,np.r_[self.q[:7],h])
    def hold(self,phase,n):
        self.seq.extend([(self.q,phase)]*n)
    def above(self,g,p,seconds=.85):
        q=self.arm.ik(p-g.off,g.R,self.arm.home())
        self.joint('approach',seconds,np.r_[q,g.pre])
    def line(self,phase,seconds,g,p):
        start=g.tcp(self.arm,self.q)
        q=self.q[:7]
        ts=np.linspace(0,1,max(4,int(np.ceil(np.linalg.norm(p-start)/.020))+1))
        qs=[self.q]
        for t in ts[1:]:
            x=start+(p-start)*t
            q=self.arm.ik(x-g.off,g.R,q)
            qs.append(np.r_[q,self.q[7:]])
        curve=CubicSpline(ts,qs)
        self.segment(phase,seconds,curve)
    def pick(self,g,p):
        high=p.copy();high[2]=.15
        self.above(g,high)
        self.line('down',.65,g,p)
        self.hold('settle',10)
        self.hand('grip',.18,g.close)
        self.hold('preload',6)
        self.line('lift',.58,g,high)
    def place(self,g,x):
        high=x.copy();high[2]=.15
        self.line('carry',1.04,g,high)
        self.line('lower',.48,g,x)
        self.hold('steady',8)
        self.hand('release',.15,g.release)
        self.hold('fall',6)
        self.line('clear',.5,g,high)

class Tool:
    """Extended middle finger. The other fingers stay above the lip."""
    tcp=Grip.tcp
    def __init__(self,angle):
        self.rot=rz(angle)
        self.R=self.rot@rx(-.5)@DOWN
        self.off=self.rot@[-.004,.083,-.1569]
        self.pre=np.array([1.5,.5,1.55,0,.012,.012,1.14,.06,.012,.012,.012,.012])

def drag(path,g,p,delta,depth=.00135):
    above=p.copy();above[2]=.15
    path.above(g,above)
    path.line('descend',.55,g,p+[0,0,.012])
    path.line('touch',.30,g,p-[0,0,depth])
    path.hold('press',6)
    path.line('drag',max(.5,np.linalg.norm(delta)/.06),g,p-[0,0,depth]+delta)
    path.line('free',.24,g,p+delta+[0,0,.016])
    path.line('back',.5,g,above+delta)
