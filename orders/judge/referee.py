"""Read-only 60 Hz verifier for independently simulated physical orders.
No adaptation of the world or controller. Arrays in SI units.
"""
from pathlib import Path
import json
import mujoco as mj
import numpy as np

HZ=60
EPS=1e-10

def _json(o):
    return json.loads(json.dumps(o,default=lambda x:x.tolist()))

def closure(seed,edges):
    """Reachability in adjacency matrix, row → column."""
    if not seed.any() or not edges.any():return seed
    while True:
        more=seed | (seed @ edges)
        if np.array_equal(seed,more):return seed
        seed=more

class Judge:
    def __init__(self,m,s,choice=None):
        self.m=m
        self.task=s['task']; self.o=o=s['order']
        self.choice=int(choice) if self.task=='C2' else None
        if self.task=='C2':assert self.choice in (0,1)
        self.n=n=len(o['colors'])
        self.bins=tuple(o['bins'])
        self.b={name:i for i,name in enumerate(self.bins)}
        self.boxes=np.array([o['bins'][k] for k in self.bins])
        self.ids=ids=np.array([m.body(f'obj{i}').id for i in range(n)])
        j=m.body_jntadr[ids]
        assert np.all(j>=0) and np.all(m.jnt_type[j]==mj.mjtJoint.mjJNT_FREE)
        self.vel=m.jnt_dofadr[j,None]+np.arange(6)
        self.palm=m.body('right_hand_link').id
        self.g=np.array([np.where(m.geom_bodyid==i)[0] for i in ids])
        assert np.all(m.geom_type[self.g]==mj.mjtGeom.mjGEOM_BOX)
        self.sizes=m.geom_size[self.g]
        self.weight=m.body_mass[ids]*(-m.opt.gravity[2])
        assert self.weight.min()>0
        # Node order is object-indexed followed by hand, other world, bins.
        nodes=np.full(m.nbody,n+1,int)
        nodes[ids]=np.arange(n)
        for name,i in self.b.items():nodes[m.body(name).id]=n+2+i
        for i in range(m.nbody):
            if m.body(i).name.startswith('right_hand_'):nodes[i]=n
        self.node=nodes[m.geom_bodyid]
        self.tot=n+2+len(self.b)
        if self.task=='C2':
            self.goal=[self.b['release']]*2
            self.goal[self.choice]=self.b['test']
        elif self.task=='C3':
            self.goal=[self.b[k] for k in ('goal','return','goal')]
        elif self.task=='A':
            self.goal=[self.b[k] for k in o['colors']]
        elif self.task=='B':
            self.goal=[self.b[k] for k in ('red','blue','source')]
        else:self.goal=[self.b['goal']]*n
        self.src=self.b.get('source',-2)
        self.k=-1
        self.run=0
        self.violation=self.fault=self.first_success=None
        self.stages={}
        self.gate=[None,None]
        self.passed=[False,False]
        self.crossings=[]
        self.registered=False
        self.first=False
        self.partial=0
        self.ride=[]
        self.read=0
        self.read_ok=False
        self.first_ids=[]
        self.gap=np.full(n,100)
        self.anchor=np.zeros((n,3))
        self.previous=np.full(n,-1)
        self.still=np.zeros(n,int)
        self.wrong_ids=set()
        self.lost=set()
        self.drop_info=[]
        self.lift=np.zeros(n,int)
        self.inflight=np.zeros(n,bool)
        self.start_lift=np.full(n,-1)
        self.retry=0
        self.last_fall=set()
        self.final_count=0
        self.success=False
        self.hist=[]
        self.totals=np.zeros(n,int)
        self.streak=np.zeros(n,int)
        self.longest=np.zeros(n,int)
        self.peak=0
        self.limit={'A':180,'B':100}.get(self.task,60)
        if self.task=='C2':self.scan=np.array(o['scan'])
        if self.task=='A':
            self.red=np.array(o['colors'])=='red'
            self.request=o['first']

    def events(self):
        if self.task=='C2':
            return {'registered':self.registered,'inspect':self.o['colors'][self.choice] if self.registered else None}
        if self.task in ('A','B'):return {'first':self.first}
        return {}

    def mark(self,name):
        if name not in self.stages:self.stages[name]=self.k/HZ

    def fail(self,name):
        if self.violation is None:self.violation={'t':self.k/HZ,'reason':name}

    def measure(self,d):
        n=self.n; g=self.g
        p=d.xpos[self.ids]
        v=d.qvel[self.vel]
        speed=np.sqrt(np.sum(v[:,:3]**2,axis=1))
        spin=np.sqrt(np.sum(v[:,3:]**2,axis=1))
        rel=(p-d.xpos[self.palm])@d.xmat[self.palm].reshape(3,3)
        centers=d.geom_xpos[g]
        ext=(np.abs(d.geom_xmat[g].reshape(*g.shape,3,3))@self.sizes[...,None])[...,0]
        low=(centers-ext).min(axis=1);high=(centers+ext).max(axis=1)
        b=self.boxes
        inframe=((np.maximum(high[None,:,:2]-b[:,None,:2],b[:,None,:2]-low[None,:,:2])
                  <=b[:,None,2:4]/2+.001+EPS).all(axis=2)&(low[:,2]>=b[:,None,4]-.001-EPS))
        force=np.zeros((self.tot,n))
        touch=np.zeros((self.tot,n),bool)
        f=np.empty(6)
        c=d.contact
        a=self.node[c.geom1];z=self.node[c.geom2]
        contacts=np.flatnonzero(((a<n)|(z<n)) & (c.exclude==0) & (c.dist<=EPS))
        frame=c.frame
        for k in contacts:
            i,j=a[k],z[k]
            if i==j:continue
            mj.mj_contactForce(self.m,d,int(k),f)
            fz=f[0]*frame[k,2]+f[1]*frame[k,5]+f[2]*frame[k,8]
            if j<n:
                force[i,j]+=fz
                touch[i,j]=True
            if i<n:
                force[j,i]-=fz
                touch[j,i]=True
        return p,rel,speed,spin,force,touch,inframe

    def support(self,force,touch,inframe,rel):
        n=self.n
        edges=force[:n] >= (.10*self.weight-EPS)
        hand=closure(force[n]>=.10*self.weight-EPS,edges)
        external=closure(np.maximum(force[n+1:],0).sum(axis=0)>=.20*self.weight-EPS,edges)
        hit=closure(touch[n],touch[:n])
        actual=hand&~external
        self.anchor[actual]=rel[actual]
        self.gap=np.where(actual,0,np.where(external,100,self.gap+1))
        self.gap[np.sum((rel-self.anchor)**2,axis=1)>(.035+EPS)**2]=100
        held=self.gap<=3
        owner=np.full(n,-1,int)
        for k,mask in enumerate(inframe):
            if not mask.any():continue
            ok=closure((force[n+2+k]>EPS)&mask,(force[:n]>EPS)&mask)
            owner[ok]=k
        return actual,held,external,hand,owner,hit

    def transport(self,index,items,y,held,actual):
        """Crossing starts at a common sample, both endpoints have positive support."""
        a,b=self.o['gates'][index]
        if self.passed[index]:return
        if not held[items].all():
            if self.gate[index] is not None:self.mark('gate_interrupted')
            self.gate[index]=None
        elif actual[items].all():
            if self.gate[index] is None and max(y[items])<=a+EPS:
                self.gate[index]=self.k
                self.mark(f'entry{index+1}')
            if self.gate[index] is not None and self.k-self.gate[index]>=6 and min(y[items])>=b-EPS:
                self.passed[index]=True
                self.crossings.append([index+1,self.gate[index]/HZ,self.k/HZ])
                self.mark(f'pass{index+1}')

    def inspect(self,p,speed,spin,held,actual,delivered,owner):
        # The public reader depends only on tag occupancy and motion.
        # Offline qualification is separate. No reset or redraw after a receipt.
        if not self.registered:
            sc=self.scan
            reading=((abs(p[:,:2]-sc[:2])<=sc[2:4]/2+EPS).all()
                     and (p[:,2]>=sc[4]-EPS).all() and (p[:,2]<=sc[5]+EPS).all()
                     and speed.max()<=.08+EPS and spin.max()<=1+EPS)
            if delivered.any():self.fail('delivery_before_registration')
            if not held.all():self.ride.clear(); self.read_ok=False
            elif actual.all():
                # Retain the Pareto front of common starting y coordinates.
                y=p[:,1]
                if not self.ride or not any((past<=y).all() for past in self.ride):
                    self.ride=[past for past in self.ride if not (past>=y).all()]
                    self.ride.append(y.copy())
            if reading:
                if self.read==0:
                    self.read_ok=bool(actual.all() and any((p[:,1]-old>=.035-EPS).all() for old in self.ride))
                self.read+=1
                if self.read>=19:
                    self.registered=True
                    self.mark('registered')
                    if not self.read_ok:self.fail('no_valid_pair_arrival')
                    else:self.mark('read_in_hand')
            else:self.read=0
        if not self.registered:return False
        i=self.choice;j=1-i
        if (delivered&(owner!=self.goal)).any():self.fail('wrong_station')
        if not self.first:
            if not held[j]:self.fail('release_not_retained')
            if delivered[j]:self.fail('premature_second')
            if delivered[i] and owner[i]==self.goal[i]:
                if not actual[j]:self.fail('unsupported_at_delivery')
                self.first=True
                self.mark('first')
        return self.first

    def process(self,p,rel,speed,spin,force,touch,inframe,clear):
        actual,held,outside,hand,owner,hit=self.support(force,touch,inframe,rel)
        stable=(speed<=.012+EPS)&(spin<=.22+EPS)&~hit&(owner>=0)
        self.still=np.where(stable,np.where(owner==self.previous,self.still+1,1),0)
        self.previous=owner
        delivered=self.still>=19
        right=owner==self.goal
        wrong=delivered&~right&(owner!=self.src)
        self.wrong_ids.update(np.flatnonzero(wrong).tolist())
        lost=np.flatnonzero(p[:,2]<-.025-EPS)
        if len(lost):
            self.lost.update(lost.tolist())
            self.fail('lost')
        counts=int(held.sum())
        self.totals[:counts]+=(self.streak[:counts]>0)
        self.streak[:counts]+=1
        self.streak[counts:]=0
        self.longest=np.maximum(self.longest,self.streak)
        self.peak=max(self.peak,counts)
        self.lift=np.where(held,self.lift+1,0)
        # A possible drop is release from a sustained carry to non-goal support.
        for i in np.flatnonzero((self.lift==7)&~self.inflight):
            self.inflight[i]=True
            self.start_lift[i]=self.k-6
            if int(i) in self.last_fall:
                self.last_fall.remove(int(i))
                self.retry+=1
        for i in np.flatnonzero(self.inflight&outside):
            self.inflight[i]=False
            if not right[i]:
                self.drop_info.append([int(i),self.start_lift[i]/HZ,self.k/HZ])
                self.last_fall.add(int(i))
        if counts:self.mark('held')
        if counts>=2 and self.streak[1]>=7:self.mark('pair')
        if counts>=3 and self.streak[2]>=7:self.mark('triple')
        if (right&delivered).any():self.mark('any_delivered')
        self.final_count=int((right&delivered).sum())
        y=p[:,1]
        if self.task in ('C1','C4'):
            self.transport(0,list(range(self.n)),y,held,actual)
            authorized=self.passed[0]
        elif self.task=='C3':
            self.transport(0,[0,1],y,held,actual)
            if self.passed[0] and not self.passed[1]:
                if not (held[0] or hand[0]):
                    self.passed[0]=False
                    self.gate=[None,None]
                    self.mark('companion_interrupted')
                else:self.transport(1,[0,2],y,held,actual)
            authorized=self.passed[1]
        elif self.task=='C2':
            authorized=self.inspect(p,speed,spin,held,actual,delivered,owner)
        elif self.task=='A':
            if not self.first:
                rc,bc=self.request
                match=(int((right&self.red).sum())==rc and int((right&~self.red).sum())==bc
                       and (right|(owner==self.src)).all() and stable.all() and clear)
                self.partial=self.partial+1 if match else 0
                if self.partial>=31:
                    self.first=True
                    self.first_ids=np.flatnonzero(right).tolist()
                    self.mark('first')
            authorized=self.first
        elif self.task=='B':
            if not self.first:
                if delivered[1] and right[1]:self.fail('second_before_first')
                if delivered[0] and right[0]:
                    self.first=True
                    self.mark('first')
            authorized=self.first
        else:raise ValueError(self.task)
        if authorized and right.all():self.mark('sorted')
        ready=authorized and right.all() and stable.all() and clear
        self.run=self.run+1 if ready else 0
        self.success=bool(self.run>=31 and self.fault is None and self.violation is None and self.k<=self.limit*HZ)
        if self.success:
            self.mark('complete')
            if self.first_success is None:self.first_success=self.k/HZ
        self.hist.append((p,force,touch,owner,held,hand,outside,stable,actual,speed,spin,
                          [clear,self.registered,self.first,*self.passed,self.success]))

    def update(self,d,t,clear):
        self.k+=1
        if not np.isfinite(t) or abs(t-self.k/HZ)>1e-7:self.fault='clock'
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():self.fault='nonfinite'
        if self.fault:self.success=False
        else:self.process(*self.measure(d),bool(clear))
        return self.events()

    def result(self):
        keys=['held','pair','triple','entry1','pass1','entry2','pass2','registered',
              'read_in_hand','any_delivered','first','sorted','complete']
        out=dict(success=self.success,stages={k:k in self.stages for k in keys},
                 progress=self.stages,first_complete_s=self.first_success,retry=self.retry,
                 samples=self.k+1,fault=self.fault,violation=self.violation,
                 first_order=self.first if self.task in ('A','B','C2') else None,
                 first_ids=self.first_ids,correct=self.final_count,wrong=len(self.wrong_ids),
                 wrong_ids=sorted(self.wrong_ids),drops=len(self.drop_info),drop_history=self.drop_info,
                 lost=len(self.lost),lost_ids=sorted(self.lost),peak_held=self.peak,
                 held_s=(np.maximum(self.longest-1,0)/HZ),at_least_s=self.totals/HZ,
                 crossings=self.crossings,ending=[self.bins[k] if k>=0 else None for k in self.previous],
                 stable_samples=self.run)
        return _json(out)

    def save(self,directory):
        dest=Path(directory);dest.mkdir(parents=True,exist_ok=True)
        keys=('xyz','vertical_N','touch','owner','held','hand','outside','stable','actual','speed','spin','flags')
        data={k:np.array(v,dtype=bool if k in ('touch','held','hand','outside','stable','actual','flags')
                  else np.int8 if k=='owner' else np.float32) for k,v in zip(keys,zip(*self.hist))}
        np.savez_compressed(dest/'judge.npz',bins=list(self.bins),**data)
        (dest/'verdict.json').write_text(json.dumps(self.result(),sort_keys=True,ensure_ascii=False)+'\n')
