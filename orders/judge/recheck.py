"""Independent replay of scored physical observations. No policy imports or queries."""
from pathlib import Path
import argparse
import sys
import json
import numpy as np
import mujoco as mj
from referee import Judge
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'station'))
import plant

def geometric_clear(m,d,hand,items,rsq):
    a=d.geom_xpos[hand,None]-d.geom_xpos[items]
    pairs=np.argwhere((a*a).sum(axis=2)<rsq)
    for i,j in pairs:
        if mj.mj_geomDistance(m,d,int(hand[i]),int(items[j]),.041,None)<.040:return False
    return True

def read_case(folder):
    folder=Path(folder)
    case=json.loads((folder/'case.json').read_text())
    # MJCF geometry ordering affects the ordering of active constraints.
    # The JSON exporter sorts keys. Restore physical model order from metadata
    # recorded at runtime; do not consume any adjudication signal.
    order=case['s']['order']
    keys=case.get('bin_order')
    if keys is None and (folder/'judge.npz').exists():
        with np.load(folder/'judge.npz',allow_pickle=False) as meta:keys=meta['bins'].tolist()
    if keys:
        assert sorted(keys)==sorted(order['bins'])
        order['bins']={k:order['bins'][k] for k in keys}
    return case

def build(case):
    m,d=plant.build(case['site'],case['s'])
    settings=case.get('settings',{})
    bench='part_mu' in settings
    if settings.get('fine'):
        m.opt.timestep*=.5
        m.opt.iterations*=2
        m.opt.tolerance*=.01
        if bench:
            m.opt.iterations=100
            m.opt.tolerance=1e-12
            m.opt.ccd_tolerance=1e-10
    if settings.get('part_mu') is not None:
        m.geom_friction[m.geom_priority==0,0]=settings['part_mu']
        for i in range(m.ngeom):
            if m.body(m.geom_bodyid[i]).name.startswith('obj'):m.geom_friction[i,0]=settings['part_mu']
    if settings.get('mu') is not None:
        for i in range(m.ngeom):
            if m.geom(i).name.startswith('right_hand_'):m.geom_friction[i,0]=settings['mu']
    return m,d

def recheck(folder,out=None):
    folder=Path(folder)
    case=read_case(folder)
    m,d=build(case)
    j=Judge(m,case['s'],case.get('choice'))
    hand=np.array([i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith('right_hand_') and (m.geom_contype[i] or m.geom_conaffinity[i])])
    items=j.g.ravel()
    rsq=(m.geom_rbound[hand,None]+m.geom_rbound[items]+.040)**2
    assert len(hand)>0
    sig=mj.mjtState.mjSTATE_INTEGRATION
    badclear=[];badevents=[]
    with np.load(folder/'trace.npz',allow_pickle=False) as trace:
        states,reported=trace['state'],trace['clear']
        assert states.shape==(len(reported),mj.mj_stateSize(m,sig))
        receipts=trace['events'] if 'events' in trace else None
        for k,v in enumerate(states):
            mj.mj_setState(m,d,v,sig)
            mj.mj_forward(m,d)
            clear=geometric_clear(m,d,hand,items,rsq)
            if bool(reported[k])!=clear:badclear.append(k)
            j.update(d,k/60,clear)
            if receipts is not None and j.events()!=json.loads(receipts[k]):badevents.append(k)
    if out is not None:
        assert Path(out).resolve()!=folder.resolve()
        j.save(out)
    previous=json.loads((folder/'verdict.json').read_text())
    fresh=j.result()
    fields=sorted(k for k in set(previous)|set(fresh) if previous.get(k)!=fresh.get(k))
    return dict(path=str(folder),count=len(states),clear_mismatch=badclear,receipt_mismatch=badevents,changed_fields=fields,
                identical=not (badclear or badevents or fields),recomputed=fresh)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',nargs='+',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    ok=True
    for i,path in enumerate(args.folder):
        dest=None if args.out is None else args.out/f'{i:03}'
        row=recheck(path,dest)
        ok &= row['identical']
        print(json.dumps(row,ensure_ascii=False),flush=True)
    raise SystemExit(0 if ok else 1)
