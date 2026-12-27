"""Calibrated palm IK and time scaling for the 60 Hz position interface."""
from pathlib import Path
from math import sin, cos, pi
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

C, S = cos(1.), sin(1.)
PALM = np.array([[-1.,0,0],[0,-S,-C],[0,-C,S]])
LAG = 60*np.array([92/2600,110/3000,70/2100,.03,18/700,18/700,.022]) - .5
LIMIT = np.array([[-6.28,-2.05,-6.28,-.18,-6.28,-1.68,-6.28],
                  [6.28,2.08,6.28,3.91,6.28,3.13,6.28]])

def yaw(a):
    c,s = cos(a),sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

def pose(x,y,z,a,off):
    """Plan relative to a virtual point beside the two distal phalanges."""
    p = np.array([x,y,z])-yaw(a)@off
    return np.array([*p,a])

def hand(bend,wide):
    straight = [.5,.2]
    folded = [1.80,1.68]
    pair = folded+straight if wide else straight+folded
    return np.array([1.60,-.45,.55,bend,*straight,*folded,*pair])

class PathError(ValueError):
    pass

class Arm:
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(Path(__file__).with_name('bundle')/'chain.xml'))
        self.d = mj.MjData(self.m)
        self.i = self.m.body('right_hand_link').id
        self.J = np.eye(7)[[0,1,3,4,5,6,2]].copy()
        self.e = np.zeros(7)

    def solve(self,p,seed=None):
        m,d,i,J,e = self.m,self.d,self.i,self.J,self.e
        a = p[3]
        u = a - np.arctan2(p[1],p[0]) + pi/2
        R = yaw(a)@PALM
        q = d.qpos
        if seed is None:
            q[:] = [np.arctan2(p[1],p[0])+.25,.3,-.23,1.35,-.72*u,2.18-.48*u*u,-.23-.68*u]
        else:
            q[:] = seed[:7]
        for _ in range(16):
            mj.mj_kinematics(m,d)
            A = R@d.xmat[i].reshape(3,3).T
            e[:3] = p[:3]-d.xpos[i]
            e[3] = .5*(A[2,1]-A[1,2])
            e[4] = .5*(A[0,2]-A[2,0])
            e[5] = .5*(A[1,0]-A[0,1])
            e[6] = -.23-q[2]
            if e@e < 1.e-15 and A[0,0]+A[1,1]+A[2,2]>2.99:
                if (q<LIMIT[0]).any() or (q>LIMIT[1]).any():
                    break
                return q.copy()
            mj.mj_comPos(m,d)
            mj.mj_jacBody(m,d,J[:3],J[3:6],i)
            try:
                step = np.linalg.solve(J,e)
            except np.linalg.LinAlgError:
                break
            q += step/max(1.,abs(step).max()/.36)
        raise PathError('unreachable palm pose',p)

def ramp(n):
    t = np.arange(1,n+1)/n
    return (t*t*(3-2*t))[:,None]

class Motion:
    """Only queue a complete, limit-checked motion. Ends at rest."""
    def __init__(self,arm,cmd,p):
        self.arm = arm
        self.q = np.array(cmd,dtype=float)
        self.p = p
        self.queue = []

    def add(self,label,arr):
        self.queue.extend((x,label) for x in arr)
        self.q = arr[-1]

    def home_to(self,p,h):
        dst = np.r_[self.arm.solve(p),h]
        n = max(75,int(np.ceil(max(abs(dst-self.q))*60)))
        self.add('prepare',self.q+ramp(n)*(dst-self.q))
        self.p = p

    def go(self,label,p,n,h=None,speed=1.5,comp=.0):
        if h is None:
            h = self.q[7:]
        dp = p-self.p
        nodes = max(3,int(np.ceil(max(np.linalg.norm(dp[:3])/.025,abs(dp[3])/.135))))
        grid = np.linspace(0.,1.,nodes+1)
        way = [self.q[:7]]
        for x in grid[1:]:
            way.append(self.arm.solve(self.p+x*dp,way[-1]))
        spline = CubicSpline(grid,way)
        t = np.linspace(0,1,51)
        rate = abs(spline(t*t*(3-2*t),1)*(6*t*(1-t))[:,None]).max()
        n = max(n,int(np.ceil(60*rate/speed)),int(np.ceil(22*abs(h-self.q[7:]).max())))
        if n>260:
            raise PathError('arm near singularity')
        u = ramp(n)
        a = spline(u[:,0])
        if comp:
            a += comp*LAG*np.diff(a,axis=0,append=a[-1:])
        self.add(label,np.column_stack((a,self.q[7:]+u*(h-self.q[7:]))))
        self.p = p

    def wait(self,label,n):
        self.queue.extend([(self.q,label)]*n)
