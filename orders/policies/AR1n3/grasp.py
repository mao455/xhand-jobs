"""Calibrated three-pad pinch. Planning dimensions in mm."""
import numpy as np
from robot import rx,rz,DOWN

# width, pitch, middle and ring base angles, thumb support y and depth
CAL=np.array([[26.0, -0.369394, 1.16284, 1.112596, 57.106932, 142.313443], [28.0, -0.372761, 1.128775, 1.078475, 56.664701, 142.48317], [30.0, -0.377142, 1.095189, 1.044814, 56.088519, 142.701521], [32.0, -0.382382, 1.061972, 1.011507, 55.397879, 142.959113], [34.0, -0.388363, 1.029039, 0.978469, 54.607824, 143.248295], [36.0, -0.394989, 0.996319, 0.945631, 53.730154, 143.562729], [38.0, -0.402186, 0.963754, 0.912934, 52.774256, 143.897089], [40.0, -0.409892, 0.931294, 0.88033, 51.747678, 144.24685]])
LOAD=np.array([.00065,.00508,.00372,0,0,0,.00254,.00172,.00252,.00172,0,0])
OPEN=np.array([0,-.0117,0,0,0,0,-.0115,0,-.0115,0,0,0])

class Grip:
    def __init__(self,width,yaw,force=3.,space=4.):
        p,a,b,y,z=[np.interp(width,CAL[:,0],v) for v in CAL.T[1:]]
        self.U=rz(yaw)
        self.R=self.U@rx(p)@DOWN
        self.offset=self.U@np.array([6,y+width/2,-z])
        self.touch=np.array([1.598,.6,.43,0,.03,.06,a,1.84+p-a,b,1.84+p-b,.03,.06])
        self.pre=self.touch+OPEN*space
        self.hold=self.touch+LOAD*force
    def arm(self,r,point,q):
        return r.ik((point-self.offset)*.001,self.R,q)

def smooth(n):
    x=np.arange(1,n+1)/n
    return x*x*(3-2*x)

class Drag(Grip):
    def __init__(self,yaw=0):
        self.U=rz(yaw)
        self.offset=self.U@np.array([-4.,108.12,-144.95])
        self.R=self.U@rx(-.38)@DOWN
        self.pre=np.array([1.6,.8,1.66,0,.01,.01,1,.20,.01,.01,.01,.01])
