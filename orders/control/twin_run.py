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
from session import R,envroot
sys.path[:0]=[str(R/'station'),str(R/'judge')]
from plant import build,job
from vision import Exposure,cal
from referee import Judge
def wrapper(folder,executable=None):
 # no evaluation state, hardware, network, memory or other developer packages mounted
 folder=Path(folder).resolve()
 args=['bwrap','--die-with-parent','--unshare-pid','--unshare-net','--ro-bind','/usr','/usr','--ro-bind','/etc','/etc','--symlink','usr/bin','/bin','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/sim','--setenv','HOME','/sim','--setenv','PYTHONHASHSEED','1','--setenv','PYTHONDONTWRITEBYTECODE','1','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1','--ro-bind',str(envroot),str(envroot)]
 return args+['--bind',str(folder),'/app','--ro-bind',str(root/'twin_worker.py'),'/worker.py','--chdir','/app',str(executable or envroot/'bin/python'),'-B','/worker.py']
def run(case,site,level,folder,out,record=False,settings=None):
 settings=settings or {}
 out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.time()
 s=case['s'];tname=s['task'];order=job(s)
 save(out/'case.json',dict(case,site=site,level=level,settings=settings));save(out/'order.json',order)
 m,d=build(site,s);init_hash=hashlib.sha256(d.qpos).hexdigest()
 if 'settle' in case:assert init_hash==case['settle'][site]['hash'],(init_hash,case['settle'][site]['hash'])
 if settings.get('fine'):
  m.opt.timestep*=.5;m.opt.iterations*=2;m.opt.tolerance*=.01
 if 'mu' in settings:
  for i in range(m.ngeom):
   if m.geom(i).name.startswith('right_hand_'):m.geom_friction[i,0]=settings['mu']
 ck=Check(m);judge=Judge(m,s,case.get('choice'))
 steps=round(1/(60*m.opt.timestep));key=s['seed']^381961
 cam=Exposure(m,s,site,key,settings.get('light',1),settings.get('material',1))
 limit={'A':180,'B':100}.get(tname,60)
 allfields=['rgb','depth','clouds','env','target']+(['ideal','mask'] if level>=2 else [])+(['geometry'] if level>=3 else [])
 save(out/'calib.json',cal)
 command=wrapper(folder,settings.get('python'))
 sigs=[];states=[];reads=[];timings=[];ph=[];acts=[];cmds=[];clearlog=[];dec=[];events=[];answers=[]
 held=late=clock=0;render=0.;error=None;branch='before';phase='init';action=d.ctrl.copy();pending=None;f={};stamp=-1.
 with (out/'worker.log').open('wb') as log:
  child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','TZ':'UTC'})
  try:
   init,needs=recv(child.stdout);fields=allfields if needs is None else [x for x in allfields if x in needs]
   raw=bool(set(fields)-{'geometry'});frame={k:None for k in fields}
   e=cam.opt.empty();e['target']=e['env'];frame.update({k:v for k,v in e.items() if k in fields})
   fifo=collections.deque()
   for n in range(limit*60+1):
    t=n/60;mj.mj_forward(m,d);clear=ck.clear(m,d);judge.update(d,t,clear);ev=judge.events()
    if branch=='before' and ev.get('registered') and judge.read_ok and judge.violation is None:
     # No decision has yet seen the new instruction. Restore the same pre-service
     # judge using its involutive identity swap and retain all pre-existing queues.
     import pickle
     snapshot=(state(m,d),fifo,frame,stamp,pending,n,phase)
     with (out/'registration.pkl').open('wb') as b:pickle.dump(snapshot,b,protocol=5)
     send(child.stdin,'fork_registration'); assert recv(child.stdout)=='forked'
     save(out/'fork.json',dict(at=n,old_choice=case['choice'],before_directive=True,stamp=stamp))
     replica=os.fork()
     if replica:
      code=os.waitpid(replica,0)[1];assert code==0,code
      assert recv(child.stdout)=='twin'
      branch='twin'
      out=out.with_name(out.name+'-other');out.mkdir()
      case=dict(case,choice=1-case['choice'])
      judge.choice=case['choice'];judge.goal=judge.goal[::-1]
      ev=judge.events()
      save(out/'case.json',dict(case,site=site,level=level,settings=settings))
      save(out/'order.json',order);save(out/'calib.json',cal)
     else:branch='natural'
    states.append(state(m,d));clearlog.append(clear);events.append(ev)
    if n%2==0:
     a=time.perf_counter()
     capture=record or n==0
     f=cam.take(d.qpos,n//2,level,not(capture or raw)) if capture or fields else {}
     if 'clouds' in f:f['target']=f['clouds'][order['colors'][0]]
     if capture:
      sigs.append([n,hashlib.sha256(f['rgb'].tobytes()+f['depth'].tobytes()).hexdigest()])
      if n==0 or record and n%60==0:np.savez_compressed(out/f'frame{n}.npz',**{k:f[k] for k in ('rgb','depth','mask','ideal') if k in f})
     fifo.append((n+4,t,{k:f[k] for k in fields}));render+=time.perf_counter()-a
    if fifo and fifo[0][0]<=n:_,stamp,frame=fifo.popleft()
    if pending and pending[0]<=n:
     _,action,phase=pending;pending=None
     d.ctrl[:]+=np.clip(np.clip(action,ck.lo,ck.hi)-d.ctrl,-ck.rate,ck.rate)
    elapsed=ipc=0.;keys=[]
    if pending is None:
     pkt=dict(t=t,joint_stamp=t,stamp=stamp,stamps=[stamp]*2,arrival=stamp+4/60 if stamp>=0 else -1.,task=tname,order=order,events=ev,q=d.qpos[:19],cmd=d.ctrl,calib=cal,**frame)
     ts=time.perf_counter();send(child.stdin,pkt)
     u,label,elapsed,keys=recv(child.stdout);ipc=time.perf_counter()-ts
     if u is None:error=[label];u=d.ctrl.copy()
     due=n+max(1,int(np.ceil(elapsed*60)))
     if 'schedule' in settings and str(n) in settings['schedule'] and branch!='twin':due=settings['schedule'][str(n)]
     pending=(due,u,label);dec.append((n,due));answers.append(u)
     if record and n in (0,4,10,30,90,180):
      import pickle
      with (out/f'packet{n}.pkl').open('wb') as fl:pickle.dump((pkt,keys,u,label),fl,protocol=5)
    else:late+=1
    ph.append(phase);acts.append(action);cmds.append(d.ctrl.copy());timings.append([stamp,elapsed,ipc]);reads.append(','.join(keys))
    held=held+1 if phase=='done' else 0
    if error or phase=='stop' or held>=49 or n==limit*60:break
    for sub in range(steps):
     mj.mj_step(m,d);clock+=1;error=ck.fault(m,d)
     if error:break
    if error:break
  finally:
   if branch=='natural':send(child.stdin,None)
   elif child.poll() is None:
    try:send(child.stdin,None);child.wait(3)
    except Exception:child.kill();child.wait()
 result=judge.result();judge.save(out);tim=np.array(timings)
 result.update(success=bool(result['success'] and not error),error=error,task=tname,site=site,level=level,id=case['id'],steps=clock,sim_s=clock*m.opt.timestep,wall_s=time.time()-start,init=init,inputs=fields,read=sorted(set(','.join(reads).split(','))-{''}),late=late,render_s=render,policy_s=tim[:,1].sum(),ipc_s=tim[:,2].sum(),end='fault' if error else 'stop' if phase=='stop' else 'done' if held>=49 else 'timeout',p_latency=np.quantile(tim[np.array(dec)[:,0],1],[.5,.95,1]),peak_mm=ck.peak*1000,init_hash=init_hash)
 np.savez_compressed(out/'trace.npz',state=states,final=state(m,d),cmd=cmds,action=acts,phase=ph,time=tim,reads=reads,clear=clearlog,decisions=dec,answers=answers,events=[dump(x) for x in events],frames=sigs)
 save(out/'result.json',result)
 save(out/'receipt.json',dict(start=start,wall=time.time()-start,command=command,size=sum(p.stat().st_size for p in out.iterdir()),files={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='receipt.json'}))
 if branch=='natural':os._exit(0)
 return result
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 for a in ('case','site','level','folder','out'):p.add_argument(a)
 p.add_argument('--record',action='store_true');p.add_argument('--settings',default='{}')
 a=p.parse_args();print(dump(run(read(a.case),a.site,int(a.level),a.folder,a.out,a.record,json.loads(a.settings))))
