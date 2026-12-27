from pathlib import Path
import sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bridge'))
from public_optics import *
rng=np.random.default_rng(51)
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'test.zst';r=Raw(path,'wb');frames=[]
 for k in range(4):
  x=rng.integers(0,256,(2,320,336,3),dtype=np.uint8)
  z=rng.integers(0,1600,x.shape[:3]).astype('f')
  z=[z/1000,z*.001,z*.0007123,z/1000][k]
  x[:]=COLORS['red'];x[1]=COLORS['blue']
  x[0,50:60,60:70]=128
  r.put(x,z);frames.append((x,z))
 r.f.close()
 for (x,z),(x0,z0) in zip(Raw(path),frames,strict=True):
  assert np.array_equal(x,x0) and np.array_equal(z,z0)
  y=Optics(dict(sequence=['red','blue']))(x,z)
  for i,c in enumerate(['red','blue']):
   valid=(z[i]>.105)&(z[i]<1.6)
   if not i:valid[50:60,60:70]=False
   v,u=np.where(valid);p=np.c_[(u-167.5)/338,(v-159.5)/338,np.ones(len(v))]*z[i,v,u,None]
   xyz=p@mat[i,3:].reshape(3,3)+mat[i,:3]
   print(i,len(p),np.max(abs(xyz-y['clouds'][c])))
   assert np.allclose(xyz,y['clouds'][c],atol=1e-6)
