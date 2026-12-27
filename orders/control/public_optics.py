import numpy as np,json,ctypes as ct,os,subprocess,hashlib,struct
from pathlib import Path
from palette import COLORS
here=Path(__file__).resolve().parent
file=here/'rgb.cpp';so=here/('_rgb'+hashlib.sha256(file.read_bytes()).hexdigest()[:12]+'.so')
if not so.exists():
 tmp=so.with_suffix('.'+str(os.getpid()))
 subprocess.run(['g++','-O3','-fPIC','-shared',str(file),'-o',str(tmp)],check=True)
 os.replace(tmp,so)
func=ct.CDLL(str(so)).clouds
func.argtypes=[ct.c_int]*2+[ct.c_void_p]*6
cal=json.loads((here/'calib.json').read_text())
mat=np.ascontiguousarray(np.c_[cal['eyes_m'],np.array(cal['R_world_to_camera']).reshape(2,9)],dtype=np.float64)
def labels(o):
 return o.get('sequence') or (o['cups']+o['parts'] if 'cups' in o else ['cyan','orange'] if 'old' in o else [o['primary'],o['tray']]+o['payload'])
class Optics:
 def __init__(self,o):
  self.names=list(dict.fromkeys(o['colors']));x=np.array([COLORS[k] for k in self.names],float);self.x=x/x.sum(1,keepdims=True)
  self.buf=np.empty((215040,3),'f');self.idx=np.empty(215040,'i')
 def empty(self):
  e=np.empty((0,3),'f')
  return dict(rgb=None,depth=None,clouds={k:e for k in self.names},env=e)
 def __call__(self,rgb,z):
  rgb=np.ascontiguousarray(rgb);z=np.ascontiguousarray(z)
  assert rgb.shape==(2,320,336,3) and rgb.dtype==np.uint8 and z.shape==(2,320,336) and z.dtype==np.float32
  n=func(z.size,len(self.names),*[a.ctypes.data for a in (rgb,z,mat,self.x,self.idx,self.buf)])
  a=self.buf[:n];ids=self.idx[:n]
  return dict(clouds={k:a[ids==i] for i,k in enumerate(self.names)},env=a[ids==len(self.names)],rgb=rgb,depth=z)
lib=ct.CDLL('libzstd.so.1')
for name in ('ZSTD_compress','ZSTD_decompress'):
 fn=getattr(lib,name);fn.restype=ct.c_size_t;fn.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t]+([ct.c_int] if name.endswith('_compress') else [])
class Raw:
 def __init__(self,path,mode='rb'):
  self.f=open(path,mode);self.buf=ct.create_string_buffer(1600000)
 def put(self,rgb,z):
  # For mm-quantized depth use reversible coding if bit exact.
  b=np.rint(z*1000).astype(np.uint16);kind=0
  if not np.array_equal(z,b.astype(np.float32)/1000):
   if np.array_equal(z,b.astype(np.float32)*np.float32(.001)):kind=1
   else:kind=2;b=z
  x=rgb.tobytes()+b.tobytes()
  size=lib.ZSTD_compress(self.buf,len(self.buf),x,len(x),1);assert size<len(self.buf)
  self.f.write(struct.pack('<BI',kind,size));self.f.write(memoryview(self.buf)[:size])
 def __iter__(self):
  while h:=self.f.read(5):
   k,n=struct.unpack('<BI',h);s=lib.ZSTD_decompress(self.buf,len(self.buf),self.f.read(n),n)
   assert s==(7 if k==2 else 5)*215040
   rgb=np.frombuffer(self.buf,'u1',645120).reshape(2,320,336,3).copy()
   b=np.frombuffer(self.buf,'f' if k==2 else 'u2',215040,645120).reshape(2,320,336).astype('f')
   yield rgb,(b if k==2 else b/1000 if k==0 else b*np.float32(.001))
