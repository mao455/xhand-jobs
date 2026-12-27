from base import *
from concurrent.futures import ProcessPoolExecutor
joints=csvr('spec/joint.csv')
lo,hi,rate,home,vel=[np.array([float(x[k]) for x in joints]) for k in ['low','high','ctrl_rate','home','urdf_vel']]
def scan(r):
 p=P(r['out']);j=int(r['task']);mobs=[0,3,11,2,3][j];a=js(p/'receipt.json')
 off=0;last=None;original=None;rows=[]
 for x in a['rows']:
    c=x['cycle'];d=p/str(c);o=js(d/'order.json');v={}
    with np.load(d/'trace.npz',allow_pickle=False) as f:
        state,final,cmd,act,tt,ph,dec,frames,offset,force=[f[k] for k in 'state final cmd action time phase decisions frames offset force'.split()]
    N=len(tt);n=np.arange(N);q=state[:,1:20]
    assert x['samples']==N and x['steps']==(N-1)*20 and abs(x['sim_s']-(N-1)/60)<1e-8
    assert offset==off and len(frames)==(N+1)//2
    off+=len(frames)
    assert np.array_equal(tt[:,0],np.where(n>=4,((n//2)*2-4)/60,-1))
    assert np.isfinite(state).all() and np.isfinite(cmd).all() and np.isfinite(act).all()
    assert np.allclose(state[:,0],state[0,0]+n/60,rtol=0,atol=1e-8)
    assert (np.allclose(state[0],last,rtol=0,atol=1e-11) if c>1 else abs(state[0,0]-.5)<1e-8 and np.max(abs(cmd[0]-home))<1e-9),d
    last=final
    src,due=dec.T
    assert src[0]==0 and np.array_equal(due[:-1],src[1:]) and due[-1]>=N
    assert np.array_equal(due-src,np.maximum(1,np.ceil(tt[src,1]*60)))
    assert np.array_equal(np.nonzero(tt[:,1])[0],src)
    assert x['late']==(tt[:,1]>1/60).sum() and x['blocked']==N-len(src)
    assert all(abs(tt[:,k].sum()-x[key])<1e-7 for k,key in [(1,'policy_s'),(2,'ipc_s')])
    assert np.max(np.abs(np.diff(cmd,axis=0))-rate/60)<1e-10
    on=np.isin(n[1:],due)[:,None]
    assert np.allclose(np.diff(cmd,axis=0),np.where(on,np.clip(np.clip(act[1:],lo,hi)-cmd[:-1],-rate/60,rate/60),0),rtol=0,atol=1e-10)
    assert np.max(np.maximum(q-hi,lo-q))<.015
    # Integration state starts with time, qpos and qvel.
    speed=np.max(abs(state[:,20+mobs*7:39+mobs*7]),axis=0)
    fit=np.max(speed/vel)
    v.update(max_speed_ratio=fit,axis=joints[np.argmax(speed/vel)]['joint'],over_axes=int(sum(speed>vel)),max_arm_rate=np.max(speed[:7]),max_hand_rate=np.max(speed[7:]))
    if j==3:
        assert force.shape==(x['steps'],3) and np.all(force[:,:2]==0)
        pull=np.flatnonzero(force[:,2]);assert len(pull)==480 and np.all(force[pull,2]==2) and np.all(np.diff(pull)==1)
    samples=[json.loads(line) for line in read(d/'judge.jsonl').splitlines()]
    assert len(samples)==N and all(y['t']==i/60 and y['stats']['tick']==i for i,y in enumerate(samples))
    stats=[y['stats'] for y in samples];s=stats[-1]
    assert s['success']==x['success'] and s['retry']==x['retry'] and s['stages']==x['stages']
    assert next((y['t'] for y in stats if y['success']),None)==x['first_complete_s']
    assert x['error']==x['fault']==None
    keep=[0,49,61,31,49][j]
    assert all(t['slow'] and t['clear'] for t in stats[-keep:]) and s['stable_samples']>=keep
    if j==1:
        first=next(i for i,y in enumerate(samples) if y['events']['scanned'])
        assert first>=18 and not samples[0]['events']['scanned']
        assert all(t['scan_pose'] and not any(x is not None for x in t['blocked_by']) and t['scan_speed']<.025 and t['scan_spin']<.35 for t in stats[first-18:first+1])
        assert all(t['returned'] and t['ordered'] and t['scanned'] for t in stats[-keep:])
        # Check the home reference across cycles against stored body positions.
        zero=state[0,20:41].reshape(3,7)[:,:3]-np.array(stats[0]['home_delta'])
        if original is None:original=zero
        assert np.max(abs(original-zero))<1e-9 and np.max(abs(original[:,:2]-np.array(js(d/'manufacture.json')['parts']['init'])[:,:2]))<1e-10
        delta=np.max(abs(np.array(s['home_delta'])),axis=0)*1000
        v.update(scan_s=first/60,x_mm=delta[0],y_mm=delta[1],z_mm=delta[2],ratio=max(delta/[14,12,4]))
    elif j==2:
        assert all(t['counts']==o['counts'] and t['parked'] and t['loss']==None and all(b>=0 and t['base_contact'][b][i] and (not b or t['crossed'][b][i]) for i,b in enumerate(t['owner'])) for t in stats[-keep:])
        v.update(cup_mm=1000*max(s['cup_error']),projection_mm=1000*min(min(s['projection_margin'][b][i]) for i,b in enumerate(s['owner'])),ratio=max(s['cup_error'])/.016)
    elif j==3:
        assert s['phase']=='holding' and s['load_steps']==480 and all(s['keeper_hits']) and s['max_shift']<=.006
        assert all(t['recycled'] and t['locked'] and t['delivery'] for t in stats[-keep:])
        v.update(shift_mm=1000*s['max_shift'],yaw_deg=s['yaw_error_deg'],ratio=max(s['max_shift']/.006,s['yaw_error_deg']/10,s['new_xy']/.005))
    else:
        assert all(t['stayed'] and t['violation']==None for t in stats)
        assert all(t['exited'] and t['seated'] and t['platform'] and all(t['payload_contact']) for t in stats[-keep:])
        dx=np.array([t['slot_delta'] for t in stats])*1000
        v.update(goal_mm=s['xy_error']*1000,yaw_deg=s['yaw_error_deg'],slot_x=abs(dx[:,:,0]).max(),slot_y=abs(dx[:,:,1]).max(),slot_up=dx[:,:,2].max(),ratio=max(s['xy_error']/.012,s['yaw_error_deg']/6))
    rows.append(dict(**r,cycle=c,samples=N,frames=len(frames),effective=len(due[due<N]),blocked=x['blocked'],late=x['late'],callback_ms=1000*x['latemax'],peak_mm=x['peak_mm'],retry=x['retry'],passed=x['success'],terminal_samples=s['stable_samples'],sim_s=x['sim_s'],policy_s=x['policy_s'],wall_s=x['wall_s'],**v))
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:
    out=[x for g in pool.map(scan,unique(),chunksize=3) for x in g]
 write(C/'信号.csv',out);print(len(out))
