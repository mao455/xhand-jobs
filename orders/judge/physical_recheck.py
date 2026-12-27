"""Replay every physical integration step from the manufacturing manifest.
Uses no policy code, stored detector verdict or rendered view during the replay.
Compares state arrays and independent safety checks against receipts afterwards.
"""
from pathlib import Path
import numpy as np
import mujoco as mj
import argparse,json
from recheck import build,geometric_clear,read_case
from referee import Judge

def simulate(folder,out=None,fine=False,mu=None):
    folder=Path(folder)
    case=read_case(folder)
    altered=fine or mu is not None
    if fine:case.setdefault('settings',{})['fine']=True
    if mu is not None:case.setdefault('settings',{})['mu']=mu
    m,d=build(case)
    j=Judge(m,case['s'],case.get('choice'))
    tick=round(1/(60*m.opt.timestep))
    hand=[];arm=[]
    for i in range(m.ngeom):
        if m.geom_contype[i]+m.geom_conaffinity[i]==0:continue
        name=m.body(m.geom_bodyid[i]).name
        if name.startswith('right_hand_'):hand.append(i)
        elif name.startswith(('link','xhand_xarm')):arm.append(i)
    items=j.g.ravel()
    robot=set(hand+arm)
    hand=np.array(hand)
    arm=set(arm)
    rsq=(m.geom_rbound[hand,None]+m.geom_rbound[items]+.040)**2
    glo,ghi=m.jnt_range[:19].T
    maxstep=np.r_[np.full(7,.05),np.full(12,5/60)]
    with np.load(folder/'trace.npz',allow_pickle=False) as a:
        states,cmd,act,final=a['state'],a['cmd'],a['action'],a['final']
        bench='decisions' not in a
        if bench:
            # Offline feasibility traces give the command before application and
            # the complete untruncated command script. Last tick can have no action.
            decisions=np.column_stack((np.arange(len(act)),np.arange(1,len(act)+1)))
            act=np.vstack([cmd[1] if len(cmd)>1 else final[-m.nu:],act,cmd[-1]])
        else:decisions=a['decisions']
    sig=mj.mjtState.mjSTATE_INTEGRATION
    tmp=np.empty(mj.mj_stateSize(m,sig))
    if states.shape!=(len(cmd),len(tmp)):raise ValueError('state length mismatch')
    max_abs=0.
    first_diff=None
    max_pos=0.
    effector=0.
    alarm=None
    peak=0.
    count=0
    cmd_err=0.
    applied={k for _,k in decisions}
    if bench:applied.add(0)
    for k,expected in enumerate(states):
        mj.mj_forward(m,d)
        j.update(d,k/60,geometric_clear(m,d,hand,items,rsq))
        mj.mj_getState(m,d,tmp,sig)
        err=float(np.max(abs(tmp-expected)))
        qerr=float(np.max(abs(d.qpos-expected[1:1+m.nq])))
        if err>0 and first_diff is None:first_diff=k
        max_abs=max(err,max_abs)
        max_pos=max(max_pos,qerr)
        pred=d.ctrl.copy()
        if k in applied:pred+=np.clip(np.clip(act[k],glo,ghi)-d.ctrl,-maxstep,maxstep)
        if bench:
            cmd_err=max(cmd_err,float(np.max(abs(d.ctrl-cmd[k]))))
            d.ctrl[:]=pred
        else:
            cmd_err=max(cmd_err,float(np.max(abs(pred-cmd[k]))))
            d.ctrl[:]=cmd[k]
        if k==len(states)-1:
            # Safety stops may occur during the next incomplete 60 Hz interval.
            steps=min(tick,max(0,round((final[0]-d.time)/m.opt.timestep)))
        else:steps=tick
        for _ in range(steps):
            mj.mj_step(m,d)
            count+=1
            q=d.qpos[:19]
            effector=max(effector,float((abs(d.qfrc_actuator[:19])-m.jnt_actfrcrange[:19,1]).max()))
            if np.any(q<glo-.015) or np.any(q>ghi+.015):alarm='joint'
            c=d.contact
            if len(c):
                peak=max(peak,float(-np.min(c.dist)))
                if alarm is None and peak>.0025:alarm='penetration'
                if alarm is None:
                    for a,b,depth in zip(c.geom1,c.geom2,c.dist):
                        if a in arm or b in arm or (a in robot and b in robot and depth<-.00065):
                            alarm='collision'
                            break
            if alarm:break
        if alarm:break
    mj.mj_getState(m,d,tmp,sig)
    final_error=float(np.abs(tmp-final).max())
    fresh=j.result()
    original=json.loads((folder/'result.json').read_text())
    prior_alarm=(original['error'] or [None])[0]
    old=json.loads((folder/'verdict.json').read_text())
    same_score=old==fresh
    same_success=original.get('accepted',original['success'])==bool(fresh['success'] and not alarm and not original['error'])
    exact=bool(not altered and not cmd_err and not max_abs and not final_error and same_score and same_success and prior_alarm==alarm and count==original.get('steps',round(original['sim_s']/(.5*m.opt.timestep if fine else m.opt.timestep))))
    if out:
        assert Path(out).resolve()!=folder.resolve()
        j.save(out)
    return dict(path=str(folder),task=case['s']['task'],site=case['site'],fine=fine,mu=mu,steps=count,
                exact=exact,first_state_difference=first_diff,state_max_abs=max_abs,qpos_max_abs=max_pos,
                terminal_max_abs=final_error,command_max_abs=cmd_err,alarm=alarm,original_alarm=prior_alarm,
                peak_mm=peak*1000,actuator_over_Nm=effector,success=bool(fresh['success'] and not alarm),
                original_success=original['success'],same_raw_verdict=same_score,recomputed=fresh)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folders',type=Path,nargs='+')
    a.add_argument('--fine',action='store_true')
    a.add_argument('--mu',type=float)
    a.add_argument('--out',type=Path)
    args=a.parse_args()
    ok=True
    for i,p in enumerate(args.folders):
        r=simulate(p,None if not args.out else args.out/f'{i:03}',args.fine,args.mu)
        print(json.dumps(r),flush=True)
        ok &= r['exact']
    if not (args.fine or args.mu is not None):raise SystemExit(0 if ok else 1)
