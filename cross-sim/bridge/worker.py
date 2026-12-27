"""Standalone control worker, serializes no scene or evaluator objects."""
import importlib.util,sys,time,pickle,traceback,os,struct
from pathlib import Path
import numpy as np
def send(f,o):
    b=pickle.dumps(o,protocol=5)
    f.write(struct.pack('<I',len(b))+b);f.flush()
def recv(f):
    n,=struct.unpack('<I',f.read(4))
    return pickle.loads(f.read(n))
if __name__=='__main__':
    out=sys.stdout.buffer
    sys.stdout=sys.stderr
    file=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(file.parent))
    t=time.monotonic()
    spec=importlib.util.spec_from_file_location('candidate',file)
    module=importlib.util.module_from_spec(spec)
    sys.modules['candidate']=module
    spec.loader.exec_module(module)
    policy=module.Policy()
    send(out,(time.monotonic()-t,bool(getattr(policy,"images",False)),bool(getattr(policy,"geometry_input",False))))
    while True:
        o=recv(sys.stdin.buffer)
        if o is None:break
        t=time.monotonic()
        try:
            if o.get('_begin'):
                if not getattr(policy,'chain_memory',False):policy=module.Policy()
                send(out,True)
                continue
            cmd,phase=policy.step(o)
            cmd=np.asarray(cmd,dtype='d')
            if cmd.shape!=(19,) or not np.isfinite(cmd).all(): raise ValueError('bad command')
            send(out,(cmd,str(phase),time.monotonic()-t))
        except Exception:
            traceback.print_exc()
            send(out,(None,'policy_error',time.monotonic()-t))
            break
