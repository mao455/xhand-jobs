from base import *
import concurrent.futures as cf
pairs=[('J1R_B-native','A',2,5),('J4G_B-native','A',14,1),('J4G_B-native','B',4,1),('J4G_B-native','B',5,1),('J4G_B-native','B',11,1),('J2R_B-native','A',12,1),('J3G_B-native','A',8,1),('J4G_A-P0','A',14,1),('J4G_adapt-final','A',14,1)]
T=C/'复验'
modes={'live':.76,'fixed':.76,'fixed65':.65,'same':.76,'same65':.65,'same82':.82}
def case(i):
 name,site,num,n=pairs[i]
 sub=name+'/'+site+'/'+name[:2]+f'-{num:03d}-{n}'
 src=B/sub;target=T/sub
 return src,target,site,n
def replay(i,mode):
 src,path,site,n=case(i);dest=path/mode
 sys.path.insert(0,str((T/'bridge').absolute()))
 import run as b, mujoco as mj
 from judge import Judge
 mfg=js(dest/'scene.json')
 m,d,steps,cap,step=b.plant(T/field(site),mfg)
 rows=[];start=time.monotonic()
 for c in range(1,n+1):
    d0=src/str(c)
    with np.load(d0/'trace.npz') as f:cmd=f['cmd'];reference=f['state']
    out=dest/str(c);out.mkdir()
    j=Judge(mfg,m,d);ck=b.Check(m)
    hands=set(ck.hand);mob=set(ck.mob)
    q=[];notes=[];contacts=[];forces=[];err=None;clock=0;t0=time.monotonic()
    for k,u in enumerate(cmd):
        mj.mj_forward(m,d);clear=ck.clear(m,d)
        events,stats=j.update(m,d,k/60,clear)
        q.append(b.state(m,d));notes.append(b.dump(dict(t=k/60,clear=clear,events=events,stats=stats)))
        d.ctrl[:]=u
        if k+1==len(cmd):break
        for l in range(steps):
            if l and mfg['task']=='J4':mj.mj_kinematics(m,d)
            j.before(m,d,(k+l/steps)/60)
            if mfg['task']=='J3':forces.append(d.xfrc_applied[m.body('new').id,:3].copy())
            step(m,d);clock+=1
            for ix,ct in enumerate(d.contact):
                a,bid=ct.geom1,ct.geom2
                if a in mob:a,bid=bid,a
                if a in hands and bid in mob and not ct.exclude:
                    f=np.zeros(6);mj.mj_contactForce(m,d,ix,f)
                    contacts.append((clock-1,a,bid,ct.dist,*f[:3],ct.friction[0]))
            err=ck.fault(m,d)
            if err:break
        if err:break
    rc=j.result()
    rc.update(mode=mode,cycle=c,cycles=n,steps=clock,sim_s=clock*m.opt.timestep,error=err,peak_mm=ck.peak*1000,success=bool(rc['success'] and not err),wall_s=time.monotonic()-t0,task=mfg['task'],serial=mfg['serial'],contacts=len(contacts),source=str(d0),max_delta=float(np.max(abs(np.array(q)-reference[:len(q)]))))
    arr=np.array(contacts).reshape(-1,8)
    rc.update(normal_N=float(np.max(arr[:,4],initial=0)),contact_steps=len(np.unique(arr[:,0])))
    if len(arr):assert np.allclose(arr[:,7],mfg['mu'])
    b.save(out/'result.json',rc);b.save(out/'manufacture.json',mfg);b.save(out/'order.json',mfg['order'])
    b.save(out/'geom.json',ck.g)
    np.savez_compressed(out/'trace.npz',state=q,cmd=cmd[:len(q)],final=b.state(m,d),contacts=arr,force=forces)
    (out/'judge.jsonl').write_text('\n'.join(notes)+'\n');rows.append(rc)
    if err:break
 b.save(dest/'receipt.json',dict(rows=rows,wall=time.monotonic()-start,files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}))
def launch(job):
 i,mode=job;src,path,site,n=case(i)
 dest=path/mode;dest.mkdir(parents=True)
 mfg=js(src/'1/manufacture.json');mfg['mu']=modes[mode];put(dest/'scene.json',mfg)
 if mode.startswith('same'):
    cmd=['./py','-B',str(C/'repeat.py'),'replay',str(i),mode]
 else:
    cmd=['./py','-B',str(T/'bridge/run.py'),str(T/field(site)),str(dest/'scene.json'),str(path/'program/policy.py'),str(dest),'--count',str(n)]
    if mode!='live':cmd.append('--fixed')
 t=time.time()
 v=subprocess.run(cmd,capture_output=True,text=True)
 put(dest/'执行.json',dict(cmd=cmd,exit=v.returncode,start=t,elapsed=time.time()-t,stderr=v.stderr,stdout=v.stdout))
 if v.returncode:print(job,v.stderr[-1200:],flush=True);return False
 print(job,[x['success'] for x in js(dest/'receipt.json')['rows']],flush=True)
 return True
def prep():
 T.mkdir(exist_ok=True)
 for source in [P('bridge'),P('field/cedar'),P('field/opal')]:
    if not (T/source.name).exists():shutil.copytree(source,T/source.name,ignore=shutil.ignore_patterns('py','*.so','.opal_build','__pycache__'))
 for i,(name,*_) in enumerate(pairs):
    src,path,site,n=case(i)
    pkg=F.joinpath(*name.split('-'))
    if not (path/'program').exists():shutil.copytree(pkg,path/'program')
    assert all(sha(path/'program'/k)==v for k,v in js(pkg/'record.json')['files'].items())
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='replay':replay(int(sys.argv[2]),sys.argv[3])
 else:
    prep();put(T/'首筛散列.json',dict(observations=sha(C/'首筛.md'),source=sha(C/'repeat.py')))
    for batch in [('live',),('fixed','fixed65','same','same65','same82')]:
        jobs=[(i,k) for k in batch for i in range(len(pairs)) if not (case(i)[1]/k).exists()]
        with cf.ThreadPoolExecutor(2 if batch[0]=='live' else 5) as pool:assert all(list(pool.map(launch,jobs)))
