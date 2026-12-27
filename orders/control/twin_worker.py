"""Separate deployment process. Observed dictionary lookups record fields, not arithmetic use."""
import importlib.util,sys,time,pickle,traceback,os,struct,random
from pathlib import Path
import numpy as np
def send(f,o):
 b=pickle.dumps(o,protocol=5);f.write(struct.pack('<I',len(b))+b);f.flush()
def recv(f):
 n,=struct.unpack('<I',f.read(4));return pickle.loads(f.read(n))
class Packet(dict):
 def __getitem__(self,k):self.read.add(k);return super().__getitem__(k)
 def get(self,k,*args):self.read.add(k);return super().get(k,*args)
 def items(self):self.read.update(self.keys());return super().items()
 def values(self):self.read.update(self.keys());return super().values()
 def copy(self):self.read.update(self.keys());return super().copy()
if __name__=='__main__':
 out=sys.stdout.buffer;sys.stdout=sys.stderr
 sys.path.insert(0,os.getcwd());random.seed(1);np.random.seed(1)
 start=time.perf_counter()
 accessed=set()
 def audit(event,args):
  if event=="open" and args and isinstance(args[0],str):
   f=args[0]
   for item in ("a1_arm.py","dexterous_grasping_real_world/policy/policy.py","visual_models.py","dinov2_vits14_pretrain.pth","resnet18-f37072fd.pth","geometry.py","robot.py"):
    if f.endswith(item) and item not in accessed:
     accessed.add(item);print("RESOURCE-OPEN",item,file=sys.stderr,flush=True)
 sys.addaudithook(audit)
 import policy
 agent=policy.Policy()
 needs=getattr(agent,'streams',None)
 send(out,(time.perf_counter()-start,needs))
 while True:
  x=recv(sys.stdin.buffer)
  if isinstance(x,str) and x=='fork_registration':
   rs=random.getstate()
   proc=os.fork()
   if proc:
    assert os.waitpid(proc,0)[1]==0
    send(out,'twin')
   else:
    random.setstate(rs)
    send(out,'forked')
   continue
  if x is None:break
  o=Packet(x);o.read=set();start=time.perf_counter()
  try:
   u,p=agent.step(o);u=np.asarray(u,dtype=float)
   if u.shape!=(19,) or not np.isfinite(u).all():raise ValueError('Invalid 19D joints')
   send(out,(u,str(p),time.perf_counter()-start,sorted(o.read)))
  except Exception:
   traceback.print_exc();send(out,(None,'policy_error',time.perf_counter()-start,sorted(o.read)));break
