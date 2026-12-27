from session import R
import ctypes as ct,os,hashlib,numpy as np,subprocess,mujoco as mj,importlib.util,functools
from public_optics import Optics,cal
C=R/'control/cameras'
def module(p):
 spec=importlib.util.spec_from_file_location('_'+p.stem,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
@functools.lru_cache
def implementation(site):
 pair=module(C/site/'optics.py')
 if site=='cedar':
  robot=module(R/'station/cedar/mechanics.py')
  return lambda m,d,f,k:pair.expose(m,d,f,k,robot)
 return pair.capture
@functools.lru_cache
def lib():
 src=C/'sensor.cpp';so=C/(hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
 if not so.exists():
  tmp=so.with_suffix('.'+str(os.getpid()));subprocess.run(['g++','-fPIC','-shared','-O3',str(src),'-o',str(tmp)],check=True);tmp.replace(so)
 fn=ct.CDLL(str(so)).sensor;fn.argtypes=[ct.c_uint,ct.c_int,ct.c_float,ct.c_float]+[ct.c_void_p]*3;fn.restype=None
 return fn
class Exposure:
 def __init__(self,m,s,site,key,light=1.,mat=1.):
  self.m=m;self.s=s;self.draw=implementation(site);self.key=key;self.d=mj.MjData(m);self.opt=Optics(s['order'])
  self.light=light;self.mat=mat;self.lookup=np.zeros(m.nbody,np.int32)
  self.environment={};idx=np.random.default_rng(key^886152).choice(9999999,m.nbody,replace=False)+1
  for i in range(m.nbody):
   name=m.body(i).name;self.lookup[i]=idx[i] if i else 0
   if i and name.startswith(('link','right_hand_','xhand','adapter')):continue
   gs=[dict(center=m.geom_pos[g].copy(),half=m.geom_size[g].copy(),rotation=m.geom_quat[g].copy()) for g in np.where(m.geom_bodyid==i)[0] if m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX]
   if gs:self.environment[i]=gs
  self.environment=dict(sorted(self.environment.items(),key=lambda item:self.lookup[item[0]]))
 def geometry(self):
  d=self.d
  return [dict(id=int(self.lookup[i]),p=d.xpos[i].copy(),R=d.xmat[i].copy().reshape(3,3),boxes=gs) for i,gs in self.environment.items()]
 def take(self,pos,f,level=3,geometry_only=False):
  d=self.d;d.qpos[:]=pos;mj.mj_kinematics(self.m,d)
  ret={}
  if level>=3:ret['geometry']=self.geometry()
  if geometry_only:return ret
  rgb,z,ids=self.draw(self.m,d,f,self.key);depth=np.empty_like(z)
  lib()(self.key,f,self.light,self.mat,rgb.ctypes.data,z.ctypes.data,depth.ctypes.data)
  ret.update(self.opt(rgb,depth))
  if level>=2:ret.update(ideal=z,mask=self.lookup[ids])
  return ret
