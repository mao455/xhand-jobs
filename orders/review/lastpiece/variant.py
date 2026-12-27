from pathlib import Path
import difflib
def apply(f,mode,p):
 assert mode=='top'
 path=Path(f)/'plan.py'
 orig=path.read_text()
 assert orig.count('def spread(self,desired,cmd,attempts):')==1
 alt=orig.replace('def spread(self,desired,cmd,attempts):','def spread(self,desired,cmd,attempts,try_top=False):')
 assert alt.count('tilted=max(abs(a.R[2]))<.999')==1
 alt=alt.replace('tilted=max(abs(a.R[2]))<.999','tilted=not try_top and max(abs(a.R[2]))<.999')
 assert alt.rstrip().endswith('return None')
 alt=alt.rstrip()[:-len('return None')]+'return None if try_top else self.spread(desired,cmd,attempts,True)\n'
 diff=''.join(difflib.unified_diff(orig.splitlines(keepends=True),alt.splitlines(keepends=True),fromfile='frozen/plan.py',tofile='diagnostic/plan.py'))
 (Path(p)/'variant.diff').write_text(diff)
 path.write_text(alt)
