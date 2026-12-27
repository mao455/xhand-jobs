from base import *
import difflib
sys.path.insert(0,'spec')
from lots import lot
def verify():
    snaps={};versions=[];subjects={}
    for p in sorted(F.glob('*/*/record.json')):
        folder=p.parent;cfg=js(p)
        files={str(x.relative_to(folder)):sha(x) for x in folder.rglob('*') if x.is_file() and x!=p and x.name!='README.md'}
        assert files==cfg['files'] and hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==cfg['sha'],p
        snaps[folder]=cfg
        name=folder.parent.name
        src=F/(name[:3]+'_A')/'P0'
        old=js(src/'record.json')['files']
        diff=[k for k in sorted(set(files)|set(old)) if files.get(k)!=old.get(k)]
        public=[k for k,h in files.items() if (P('kit')/k).is_file() and sha(P('kit')/k)==h]
        versions.append(dict(package=str(folder),code=cfg['sha'],policy=files['policy.py'],record=sha(p),time=cfg['time'],count=cfg['count'],reason=cfg['reason'],files=len(files),changed_vs_P0=' '.join(diff),kit=len(public),other=' '.join(k for k in files if k not in public),A1_assets=sum(x.startswith('sources/') for x in files)))
        if folder!=src:
            chunks=[]
            for k in diff:
                if k.endswith('.py') and not k.startswith('sources/'):
                    chunks+=difflib.unified_diff(read(src/k).splitlines(True) if k in old else [], read(folder/k).splitlines(True) if k in files else [],str(src/k),str(folder/k))
            diffdir=C/'版本差异';diffdir.mkdir(exist_ok=True)
            (diffdir/f'{name}-{folder.name}.diff').write_text(''.join(chunks))
    write(C/'版本.csv',versions)
    runmap=groups(plans(),lambda r:r['out']);summary=[]
    assert set(snaps)==set(map(pack,plans()))
    for out,rows in runmap.items():
        assert sum(x['reuse']=='False' for x in rows)==1
        assert len({tuple(x[k] for k in 'task n unit instance family site code'.split()) for x in rows})==1
        orig=next(x for x in rows if x['reuse']=='False')
        p=P(out); rec=js(p/'receipt.json'); meta=js(p.with_suffix('.json'))
        assert meta['ret']==0 and P(meta['pack'])==pack(orig).absolute()
        assert P(meta['cmd'][3])==(P('field')/field(orig['site'])).absolute()
        assert P(meta['cmd'][4]).stem==orig['instance'] and int(meta['cmd'][-1])==int(orig['n'])
        for r in rows:
            h=snaps[pack(r)]
            assert h['sha']==r['code'] and h['count']==int(r['used'])
            assert h['files']==snaps[pack(orig)]['files'] and h['files']['policy.py']==rec['policy']
        assert rec['count']==len(rec['rows'])==int(orig['n'])
        assert set(x['cycle'] for x in rec['rows'])==set(range(1,rec['count']+1))
        for x in rec['rows']:
            d=p/str(x['cycle']);m=js(d/'manufacture.json');u=orig['instance']
            assert x==js(d/'result.json') and x['task']==m['task']=='J'+orig['task'] and x['serial']==m['serial']==orig['unit']
            assert m['family']==orig['family'] and js(d/'order.json')==m['order'] and x['mode']=='live' and x['cycles']==rec['count']
            assert m==lot(int(orig['task']),m['seed'],orig['family']=='variant') and m==subjects.setdefault(u,m)
        summary.append(dict(**orig,field=field(orig['site']),aliases=' '.join(r['author']+'-'+r['version'] for r in rows if r!=orig),receipt=sha(p/'receipt.json'),scene=sha(p/'1/manufacture.json'),epoch=rec['start'],wall=rec['wall'],init=rec['init'],external_s=meta['end']-meta['start']))
    assert len({x['serial'] for x in subjects.values()})==len(subjects)==64
    write(C/'运行归属.csv',summary)
    print(len(snaps),len(set(x['sha'] for x in snaps.values())),len(summary),len(subjects))
    return {k for k,v in runmap.items() if len(v)>1}
if __name__=='__main__':
    shared=verify()
    path=P('review/analysis/analyze.py')
    inp=read(path)
    out=inp.replace('if len(rows) > 1:\n            for r in rows:\n                audit.add(r, "SHARED_OUT"', 'if len(rows) > 1 and not verified_alias(rows):\n            for r in rows:\n                audit.add(r, "SHARED_OUT"')
    out=out.replace('def inspect_row(','''def task_id(v):
    return int(v[1]) if type(v)==str and v in ("J1","J2","J3","J4") else index(v)

def verified_alias(rows):
    # Validate all frozen files and the mapped run again before allowing shared outputs.
    if not hasattr(verified_alias,'checked'):
        from validate import verify
        verified_alias.checked=verify()
    return rows[0].out in verified_alias.checked and len({tuple(r.meta[k] for k in "task n site instance unit family code".split()) for r in rows})==1 and sum(r.meta["reuse"]=="False" for r in rows)==1

def inspect_row(''').replace('index(raw.get("task"))','task_id(raw.get("task"))').replace('index(result[k]) != expected','(task_id(result[k]) if k=="task" else index(result[k])) != expected')
    (C/'compatible.py').write_text(out)
    (C/'兼容.diff').write_text(''.join(difflib.unified_diff(inp.splitlines(True),out.splitlines(True),str(path),str(C/'compatible.py'))))
