from repeat import *
def values(p):
 x=js(p/'result.json')
 with np.load(p/'trace.npz') as tr:cmd=tr['cmd'];q=tr['state'];final=tr['final']
 y=json.loads(read(p/'judge.jsonl').splitlines()[-1])['stats'];j=x['task']
 v={}
 if j=='J1':v.update(y_mm=max(abs(a[1])*1000 for a in y['home_delta']),x_mm=max(abs(a[0])*1000 for a in y['home_delta']))
 if j=='J2':v.update(projection_mm=1000*min(min(y['projection_margin'][b][i]) for i,b in enumerate(y['owner']) if b),counts=str(y['counts']))
 if j=='J3':v.update(yaw_deg=y['yaw_error_deg'],shift_mm=y['max_shift']*1000,load_steps=y['load_steps'])
 if j=='J4':v.update(goal_mm=y['xy_error']*1000,yaw_deg=y['yaw_error_deg'],stay=y['stayed'])
 return x,cmd,q,final,v
def summarize():
 row=[];compare=[];receipts=[]
 for i in range(len(pairs)):
    src,path,site,n=case(i)
    for k in modes:
        p=path/k;z=js(p/'receipt.json');m=js(p/'执行.json')
        assert m['exit']==0
        for name,h in z['files'].items():
            if name.endswith('.log'):continue
            assert sha(p/name)==h
        receipts.append(dict(path=str(p),receipt=sha(p/'receipt.json'),scene=sha(p/'scene.json'),code=js(path/'program/record.json')['sha'],elapsed=m['elapsed'],exit=m['exit'],wall=z['wall'],mode=k,cmd=m['cmd']))
    for c in range(1,n+1):
        root=dict(case=i,program=pairs[i][0],site=site,instance=src.name,cycle=c,source=str(src/str(c)))
        data={'original':values(src/str(c))}
        for k in modes:
            if (path/k/str(c)/'result.json').exists():data[k]=values(path/k/str(c))
        for k,(x,cmd,q,fin,v) in data.items():
            row.append(dict(**root,test=k,mu=modes.get(k,.76),dir=str((src if k=='original' else path/k)/str(c)),**{l:x.get(l) for l in ['success','sim_s','steps','wall_s','policy_s','ipc_s','render_s','perception_s','late','blocked','latemax','peak_mm','retry','error','fault','contact_steps','normal_N']},**v))
        for base,test in [('original',k) for k in modes]+[('fixed','live'),('fixed','fixed65'),('same65','fixed65'),('same','same65'),('same','same82')]:
            info=dict(**root,base=base,test=test)
            if base not in data or test not in data:compare.append(dict(**info,status='unknown'));continue
            a,u,q,ef,_=data[base];b,v,s,gf,_=data[test]
            size=min(len(u),len(v));delta=np.max(abs(u[:size]-v[:size]),axis=1)
            diff=np.flatnonzero(delta>1e-10)
            j=int(a['task'][1]);nb=[0,3,11,2,3][j]
            def bodies(y):return y[:,20:20+7*nb].reshape(-1,nb,7)[:,:,:3]
            shift=np.linalg.norm(bodies(q[:size])-bodies(s[:size]),axis=2)*1e3
            end_shift=np.linalg.norm(bodies(q[-1:])-bodies(s[-1:]),axis=2)*1e3
            verdict=('both_pass' if a['success'] else 'rescued') if b['success'] else ('broken' if a['success'] else 'both_fail')
            if test=='same':
                assert np.array_equal(ef,gf) and np.array_equal(q,s) and np.array_equal(u,v)
                assert sha(src/str(c)/'judge.jsonl')==sha(path/test/str(c)/'judge.jsonl')
            if base=='original' and test.startswith('same'):assert np.array_equal(u,v)
            compare.append(dict(**info,status=verdict,same_samples=len(u)==len(v),identical_state=np.array_equal(q,s),sim_delta=b['sim_s']-a['sim_s'],first_cmd_diff=diff[0] if len(diff) else '',cmd_peak_rad=delta.max(),peak_piece_mm=shift.max(),final_piece_mm=end_shift.max(),terminal_q_rad=np.max(abs(q[-1,1:20]-s[-1,1:20]))))
 write(C/'复验逐单.csv',row);write(C/'复验配对.csv',compare);write(C/'复验命令.csv',receipts)
 agg=[]
 for (base,test),z in groups(compare,lambda r:(r['base'],r['test'])).items():
    g=groups(z,lambda r:r['case'])
    codes=co.Counter(x['status'] for x in z)
    a=dict(base=base,test=test,groups=len(g),orders=len(z),**{k:codes[k] for k in ['both_pass','rescued','broken','both_fail','unknown']},same_state=sum(x['identical_state'] for x in z),cmd_difference=sum(x['cmd_peak_rad']>1e-10 for x in z),length_difference=sum(not x['same_samples'] for x in z),peak_piece_mm=max(x['peak_piece_mm'] for x in z),final_piece_mm=max(x['final_piece_mm'] for x in z))
    print(base,test,a['same_state'],a['cmd_difference'],a['length_difference'],round(a['peak_piece_mm'],4),round(a['final_piece_mm'],4));agg.append(a)
 write(C/'复验统计.csv',agg)
if __name__=='__main__':summarize()
