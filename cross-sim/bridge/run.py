"""Time-stamped workstation; policy runs as a separate process."""
from pathlib import Path
import sys,numpy as np,mujoco as mj,json,hashlib,time,os,subprocess,select,collections,traceback,shutil
from public_optics import Raw,Optics
from worker import send,recv
root=Path(__file__).resolve().parent
def dump(o):
 return json.dumps(o,ensure_ascii=False,sort_keys=True,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
def save(p,o):
 p=Path(p);tmp=p.with_suffix('.tmp'+str(os.getpid()));tmp.write_text(dump(o)+'\n');os.replace(tmp,p)
def read(p):return json.loads(Path(p).read_text())
def digest(p):
 with open(p,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
sig=mj.mjtState.mjSTATE_INTEGRATION
def state(m,d):
 a=np.empty(mj.mj_stateSize(m,sig));mj.mj_getState(m,d,a,sig);return a
def plant(site,s):
 sys.path.insert(0,str(Path(site).resolve()))
 import station
 m,d=station.build(s)
 tick=round(1/(60*m.opt.timestep))
 step=getattr(station,'advance',mj.mj_step)
 for _ in range(tick*30):step(m,d)
 mj.mj_forward(m,d)
 return m,d,tick,station.capture,step
class Check:
 def __init__(self,m):
  g=[m.geom(i).name for i in range(m.ngeom)]
  self.g=g;self.hand=np.array([i for i,n in enumerate(g) if n.startswith('right_hand_') and m.geom_contype[i]+m.geom_conaffinity[i]>0],int)
  self.arm={i for i,n in enumerate(g) if n.startswith(('link','adapter'))}
  self.robot=self.arm|set(self.hand)
  self.mob=np.array([i for i in range(m.ngeom) if i not in self.robot and m.body_weldid[m.geom_bodyid[i]] and m.geom_contype[i]+m.geom_conaffinity[i]>0],int)
  assert len(self.hand) and len(self.mob)
  self.dist=(m.geom_rbound[self.hand,None]+m.geom_rbound[self.mob]+.04)**2
  self.lo,self.hi=m.jnt_range[:19].T;self.rate=np.r_[np.full(7,3.),np.full(12,5.)]/60
  self.peak=0.
 def clear(self,m,d):
  v=d.geom_xpos[self.hand,None,:]-d.geom_xpos[self.mob]
  a,b=np.nonzero(np.einsum('ijk,ijk->ij',v,v)<self.dist)
  return all(mj.mj_geomDistance(m,d,int(self.hand[j]),int(self.mob[k]),.041,None)>=.04 for j,k in zip(a,b))
 def fault(self,m,d):
  q=d.qpos[:19]
  if (q<self.lo-.015).any() or (q>self.hi+.015).any():return ['joint',int(np.argmax(np.maximum(self.lo-q,q-self.hi))),max((self.lo-q).max(),(q-self.hi).max())]
  c=d.contact
  if not len(c):return
  self.peak=max(self.peak,-c.dist.min())
  if self.peak>.0025:
   a=c[int(c.dist.argmin())];return ['penetration',self.g[a.geom1],self.g[a.geom2],self.peak]
  for a,b,e in zip(c.geom1,c.geom2,c.dist):
   if a in self.arm or b in self.arm or (e<-.00065 and a in self.robot and b in self.robot):return ['collision',self.g[a],self.g[b],e]
def cycle(s,plantargs,w,out,images,index,count,offset,mode='live',dev=None,record=True):
 from judge import Judge
 m,d,tick,capture,step=plantargs
 o=s['order'];ck=Check(m);j=Judge(s,m,d)
 out.mkdir(parents=True,exist_ok=True)
 save(out/'order.json',o);save(out/'manufacture.json',s)
 raw=Raw(out/'rgbd.zst','wb') if record else None
 opt=Optics(o);frame=opt.empty();fifo=collections.deque();stamp=-1.
 pending=None;held=0;phase='init';error=None;clock=0;over=0;render=0;perception=0;notes=[];feed=[];start=time.perf_counter()
 a=d.ctrl.copy();tim=[];picture=[];q=[];ph=[];act=[];cmd=[];evidence=[];last_t=-1;decisions=[];forces=[]
 for n in range(round(o['limit']*60)+1):
  t=n/60
  mj.mj_forward(m,d)
  clear=ck.clear(m,d)
  events,stats=j.update(m,d,t,clear)
  assert not set(events)-{'scanned'}
  q.append(state(m,d));notes.append(dict(t=t,clear=clear,events=events,stats=stats))
  if n%2==0:
   t0=time.perf_counter()
   rgb,z=capture(m,d,n//2+offset,s['seed']^518925)
   t1=time.perf_counter();f=opt(rgb,z);t2=time.perf_counter()
   render+=t1-t0;perception+=t2-t1
   if raw:raw.put(rgb,z)
   picture.append(hashlib.sha256(rgb.tobytes()+z.tobytes()).digest())
   fifo.append((n+4,t,f))
  if fifo and fifo[0][0]<=n:_,stamp,frame=fifo.popleft()
  if pending is not None and n>=pending[0]:
   _,a,phase,last_t=pending;pending=None
   d.ctrl[:]+=np.clip(np.clip(a,ck.lo,ck.hi)-d.ctrl,-ck.rate,ck.rate)
  pkt=dict(order=o,task=s['task'],q=d.qpos[:19].copy(),cmd=d.ctrl.copy(),stamp=stamp,stamps=[stamp,stamp],arrival=stamp+4/60 if stamp>=0 else -1.,joint_stamp=t,t=t,events=events,clouds=frame['clouds'],target=frame['clouds'][o['primary']],env=frame['env'],cycle=index,cycles=count)
  if dev is not None:
   f={k:v for k,v in pkt.items() if k not in ['clouds','target','env','order']}
   if n%2==0:f.update(clouds=pkt['clouds'],env=pkt['env'])
   feed.append(f)
  elapsed=delay=0.
  if pending is None:
   if images:pkt.update(rgb=frame['rgb'],depth=frame['depth'])
   t0=time.perf_counter()
   send(w.stdin,pkt)
   if not select.select([w.stdout],[],[],90)[0]:v,l,elapsed=None,'timeout',90.
   else:v,l,elapsed=recv(w.stdout)
   delay=time.perf_counter()-t0
   if v is None:error=[l];v=d.ctrl.copy()
   # 1 tick sample-and-hold. Production run uses measured callback processing time.
   due=n+(max(1,int(np.ceil(elapsed*60))) if mode=='live' else 1)
   pending=(due,v,l,n);decisions.append((n,due))
  else:over+=1
  ph.append(phase);act.append(a);cmd.append(d.ctrl.copy());tim.append([stamp,elapsed,delay])
  held=held+1 if phase=='done' else 0
  if error or phase=='stop' or held>o['finish_s']*60 or n==round(o['limit']*60):break
  for k in range(tick):
   if k and s['task']=='J4':mj.mj_kinematics(m,d)
   j.before(m,d,(n+k/tick)/60)
   if s['task']=='J3':forces.append(d.xfrc_applied[m.body('new').id,:3].copy())
   step(m,d);clock+=1
   error=ck.fault(m,d)
   if error:break
  if error:break
 if raw:raw.f.close()
 outcome=j.result()
 code=outcome.pop('success');tt=np.array(tim)
 ret=dict(**outcome,task=s['task'],serial=s['serial'],cycle=index,cycles=count,success=bool(code and not error),error=error,steps=clock,sim_s=clock*m.opt.timestep,policy_s=tt[:,1].sum(),ipc_s=tt[:,2].sum(),latemax=tt[:,1].max(),late=(tt[:,1]>1/60).sum(),blocked=over,render_s=render,perception_s=perception,wall_s=time.perf_counter()-start,peak_mm=ck.peak*1000,mode=mode)
 np.savez_compressed(out/'trace.npz',state=q,final=state(m,d),cmd=cmd,action=act,phase=ph,time=tt,frames=np.array(picture,dtype='V32'),decisions=decisions,force=forces,offset=offset)
 (out/'judge.jsonl').write_text(''.join(dump(k)+'\n' for k in notes))
 save(out/'result.json',ret)
 if dev is not None:
  dev.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(dev/'obs.npz',obs=np.array(feed,dtype=object),phase=ph,cmd=cmd,action=act,time=tt)
  save(dev/'order.json',o)
  if record:os.link(out/'rgbd.zst',dev/'rgbd.zst')
  save(dev/'feedback.json',dict(task=s['task'],sim_s=ret['sim_s'],completed=ret['success'],alarm=error[0] if error else None,cycle=index))
 return ret,len(picture)
def simulate(site,s,file,out,count=1,dev=None,mode='live',record=True):
 out=Path(out);file=Path(file).resolve();out.mkdir(parents=True,exist_ok=True)
 st=time.time()
 args=plant(site,s);off=0;rows=[]
 with (out/'worker.log').open('wb') as err:
  w=subprocess.Popen([sys.executable,'-B',str(root/'worker.py'),str(file)],cwd=file.parent,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err)
  try:
   if not select.select([w.stdout],[],[],90)[0]:raise TimeoutError()
   init,images,geom=recv(w.stdout);assert not geom
   for i in range(1,count+1):
    if i>1:
     send(w.stdin,{'_begin':True});assert recv(w.stdout)
    r,n=cycle(s,args,w,out/str(i),images,i,count,off,mode,(Path(dev)/str(i) if count>1 else Path(dev)) if dev else None,record)
    off+=n;rows.append(r)
    if r['error']:break
   if w.poll() is None:
    try:send(w.stdin,None)
    except BrokenPipeError:pass
    w.wait(timeout=10)
  finally:
   if w.poll() is None:w.kill();w.wait()
 save(out/'receipt.json',dict(start=st,wall=time.time()-st,init=init,policy=digest(file),images=images,count=count,steps=sum(r['steps'] for r in rows),rows=rows,files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='receipt.json'}))
 return rows
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('site');p.add_argument('scene');p.add_argument('file');p.add_argument('out');p.add_argument('--count',type=int,default=1);p.add_argument('--dev');p.add_argument('--fixed',action='store_true');p.add_argument('--compact',action='store_true')
 a=p.parse_args();print(dump(simulate(a.site,read(a.scene),a.file,a.out,a.count,a.dev,'fixed' if a.fixed else 'live',not a.compact)))
