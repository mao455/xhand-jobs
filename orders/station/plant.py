"""Physical deliveries. All public dimensions in metres. Factory and analyst only use scene() and build().
For operation use job(s), camera data and the position control interface. This module has no order draw."""
import copy
from functools import lru_cache
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from math import pi
from random import Random
import xml.etree.ElementTree as ET
import mujoco as mj
from scipy.spatial.transform import Rotation

HOME = Path(__file__).resolve().parent
COLORS = {'red':(230,32,28),'blue':(35,62,230),'green':(36,210,56)}
TASKS = ('C1','C2','C3','A','B','C4')
def _box(lengths,pos=(0,0,0)):
    return [list(pos),list(lengths)]

def _scoop(head,width,handle):
    # 3-sided open scoop. +x is handle. Pickup lip and top open. Origin at centre of AABB.
    x=-handle/2
    return [_box([head,width,.006],[x,0,-.009]),
        _box([head-.005,.005,.018],[x-.0025,-width/2+.0025,.003]),
        _box([head-.005,.005,.018],[x-.0025,width/2-.0025,.003]),
        _box([.005,width,.018],[x+head/2-.0025,0,.003]),
        _box([handle,.024,.024],[head/2,0,0])]

def scene(task,seed,family=0,simple=False):
    """Family indexes a manufacturing option, seed indexes a loading operation."""
    assert task in TASKS
    rng=Random(int(seed))
    def plus(v):return rng.uniform(-v,v)
    def tray(x,y,length,width,height=.018):return [x,y,length,width,.006,height]
    x=.440 + (0 if simple else plus(.012))
    y=0 if simple else plus(.006)
    o=dict(colors=['red','blue'],bins={},gates=[],stands=[],drawings=[])
    parts=[]
    def item(geom,xyz,rpy=(0,0,0),density=475):
        # drawings contain full dimensions, no material, mass or pose
        o['drawings'].append(geom)
        parts.append(dict(xyz=list(xyz),rpy=list(rpy),rho=density*(1+plus(.06))))
    f=int(family)
    # Nonnegative family ids map to specific combinations of stock sizes.
    a,b,c=f%3,(f//3)%3,(f//9)%3
    if task.startswith('C'):
        if task in ('C3','C4'):o['colors'].append('green')
        n=3 if task=='C4' else 2
        size=[(.022+.001*a) if n==3 else (.028+.002*a),.036+.002*b,.056+.003*c]
        pitch=size[0]+.003
        sy={'C1':-.15,'C2':-.18,'C3':-.20,'C4':-.15}[task]+y
        stands=[[x+(i-(n-1)/2)*pitch,sy] for i in range(n)]
        if task=='C3':
            stands.append([x+.081,y])
            o['gates']=[[-.135,-.070],[.070,.135]]
            o['bins']={'return':tray(x-.075,y,.136,.106),'goal':tray(x,.20+y,.195,.150)}
        elif task=='C2':
            o['scan']=[.44,-.030,.240,.105,.040,.260]
            o['bins']={'test':tray(x-.104,.14+y,.162,.150),'release':tray(x+.104,.14+y,.162,.150)}
        else:
            o['gates']=[[-.05,.05]]
            o['bins']={'goal':tray(x,.15+y,.21,.17)}
        for px,py in stands:
            o['stands'].append([px,py,size[0]-.008,.020,.042])
            offset=(0,0,0) if simple else (plus(.0006),plus(.001),plus(.018))
            item([_box(size)],[px+offset[0],py+offset[1],.042+size[2]/2+.0001],(0,0,offset[2]),420)
    elif task=='A':
        o['colors']=['red']*4+['blue']*4
        o['first']=[rng.choice([1,2]),rng.choice([1,2])]
        sy=-.114+y
        o['bins']={'source':tray(x,sy,.254,.206,.044),
                   'red':tray(x-.105,.125+y,.183,.163,.033),
                   'blue':tray(x+.105,.125+y,.183,.163,.033)}
        size=[.036+.002*a,.028+.002*b,.026+.002*c]
        order=list(range(8))
        rng.shuffle(order)
        for k in order:
            if simple:
                xyz=[x+((k%4)-1.5)*.057,sy+((k//4)-.5)*.085,.006+size[2]/2+.0001]
                rpy=[0,0,0]
            else:
                xyz=[x+((k%2)-.5)*.084+plus(.009),
                     sy+(((k//2)%2)-.5)*.074+plus(.006),
                     .057+(k//4)*.075+plus(.003)]
                rpy=[plus(.32),plus(.32),plus(pi)]
            item([_box(size)],xyz,rpy,610)
    else:
        sy=-.123+y
        o['colors'].append('green')
        o['bins']={'source':tray(x,sy,.258,.236,.028),
                   'red':tray(x-.112,.127+y,.200,.179,.026),
                   'blue':tray(x+.112,.127+y,.200,.179,.026)}
        drawing=_scoop(.058+.002*a,.054+.002*b,.074+.002*c)
        # Lay green horizontal, then red on green. Shift the crossing to the handle.
        # Blue is free at the front. Reference is the same set in separate lanes.
        if simple:
            plan=[(0,.075,.0181,0),(0,-.075,.0181,pi),(0,0,.0181,0)]
        else:
            plan=[(.019,.027,.046,pi/2) if seed%2 else (0,.029,.046,pi),
                  (plus(.022),-.076,.0181,pi),
                  (0,.029,.0181,0)]
        for dx,dy,z,theta in plan:
            jitter=0 if simple else 1
            item(drawing,[x+dx+jitter*plus(.003),sy+dy+jitter*plus(.002),z],
                 (0,0,theta+jitter*plus(.040)),570)
    return dict(task=task,order=o,parts=parts,seed=int(seed),family=f,simple=bool(simple),
                mu=.76+plus(.06),settle=1.25 if task in ('A','B') else .5)

def job(s):
    return copy.deepcopy(s['order'])

def _v(xs):
    return ' '.join(format(v,'.16g') for v in xs)

def _lot(s,world,cedar):
    o=s['order']
    def fixed(name,xyz):
        return ET.SubElement(world,'body',name=name,pos=_v(xyz))
    def shape(body,name,pos,size,color=None,rho=None):
        grey=.63 if name.endswith('_base') else .51
        rgba=_v([a/255 for a in COLORS[color]]+[1]) if color else _v([grey]*3+[1])
        g=ET.SubElement(body,'geom',name=name,pos=_v(pos),size=_v([v/2 for v in size]),
                        type='box',rgba=rgba)
        if cedar:g.set('class','hard')
        if rho is not None:g.set('density',str(rho))
    for name,(x,y,l,w,z,h) in o['bins'].items():
        b=fixed(name,(x,y,z))
        # Inner lip coordinates are the acceptance footprint.
        shape(b,name+'_base',[0,0,-z/2],[l+.010,w+.010,z])
        for k in [-1,1]:
            shape(b,name+f'_x{k}',[k*(l+.005)/2,0,h/2],[.005,w,h])
            shape(b,name+f'_y{k}',[0,k*(w+.005)/2,h/2],[l+.010,.005,h])
    for i,(x,y,l,w,z) in enumerate(o['stands']):
        name='stand'+str(i)
        shape(fixed(name,(x,y,z)),name+'_base',[0,0,-z/2],[l,w,z])
    for i,p in enumerate(s['parts']):
        name='obj'+str(i)
        xyzw=Rotation.from_euler('xyz',p['rpy']).as_quat()
        b=ET.SubElement(world,'body',name=name,pos=_v(p['xyz']),quat=_v([xyzw[3],*xyzw[:3]]))
        ET.SubElement(b,'freejoint',name=name+'_free')
        for j,(pos,size) in enumerate(o['drawings'][i]):
            shape(b,name+f'_{j}',pos,size,o['colors'][i],p['rho'])

@lru_cache(maxsize=2)
def _impl(site):
    assert site in ('cedar','opal')
    spec=spec_from_file_location('orders_'+site,HOME/site/'assembly.py')
    engine=module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine

def release(site,s):
    """Pre-settle release, for load and material tests only."""
    return _impl(site).build(s,lambda world,cedar:_lot(s,world,cedar))

def build(site,s):
    """Returns (m,d) after passive settling with home command, t reset only."""
    m,d=release(site,s)
    mj.mj_step(m,d,nstep=round(s['settle']/m.opt.timestep))
    d.time=0.
    mj.mj_forward(m,d)
    return m,d
