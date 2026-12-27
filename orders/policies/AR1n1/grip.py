import numpy as np
from robot import DOWN,rx,rz
TILT=.42
ROT=rx(-TILT)@DOWN
CENTER=np.array([.0058,.060,.0])
def pose(pos,yaw):
    Z=rz(yaw)
    return pos-Z@CENTER,Z@ROT

def hand(gap, squeeze=0):
    # gap in millimetres
    t=.45+(60-gap/2-34.3)/90
    a=1.15+(76.1-60-gap/2)/86
    return np.array([1.616,t+squeeze,.35,0,.006,.006,a+.55*squeeze,.35,a-.032+.55*squeeze,.35,.006,.006])
