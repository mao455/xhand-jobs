"""Non-scoring unit tests. Mock contact traces test rules, actual MuJoCo tests test sampling."""
from pathlib import Path
from functools import lru_cache
from tempfile import TemporaryDirectory
import json
import sys
import unittest
import numpy as np
import mujoco as mj
from referee import Judge
from recheck import recheck
import plant

@lru_cache(None)
def fixture(task):
    s=plant.scene(task,9113200,13,True)
    m,_=plant.build('cedar',s)
    return m,s

class Mock(Judge):
    """Locations and forces are explicit test inputs, not kinematic trajectories."""
    def __init__(self,task,choice=0):
        super().__init__(*fixture(task),choice)
    def frame(self,owners,steps=1,*,y=0.,clear=True,link=None,stack=None,brace=None,
              shift=0.,speed=0.,spin=0.,height=.12):
        n=self.n
        assert len(owners)==n
        p=np.tile([.44,0.,height],(n,1))
        p[:,1]=y
        rel=np.zeros_like(p); rel[:,0]=shift
        force=np.zeros((self.tot,n))
        inside=np.zeros((len(self.b),n),bool)
        for i,name in enumerate(owners):
            if name is None:continue
            r={'H':n,'X':n+1}.get(name)
            if r is None:
                bi=self.b[name];r=n+2+bi
                inside[bi,i]=True
            force[r,i]=self.weight[i]
        if stack:
            i,j=stack
            force[:,j]=0
            force[i,j]=self.weight[j]
            force[j,i]=-self.weight[j]
        if link:
            i,j=link
            force[i,j]=self.weight[j]
            force[j,i]=-self.weight[j]
            force[n,i]+=self.weight[j]
        if brace is not None:force[n+1,brace]=.45*self.weight[brace]
        for _ in range(steps):
            self.k+=1
            self.process(p,rel,np.full(n,speed),np.full(n,spin),force,force!=0,inside,clear)
        return self
    def arrive(self,waiting=19):
        self.frame('HH',y=-.15)
        self.frame('HH',waiting,y=-.03)
        return self

GG=['goal']*2
GHG=['goal','return','goal']

class RuleTests(unittest.TestCase):
    def test_c1_critical_duration_and_end(self):
        j=Mock('C1')
        j.frame('HH',6,y=-.05).frame('HH',y=.05)
        j.frame(GG,30)
        self.assertFalse(j.success)
        j.frame(GG)
        self.assertTrue(j.success)
        j.frame(GG,clear=False)
        self.assertFalse(j.success)
        self.assertAlmostEqual(j.result()['held_s'][1],.1)
        self.assertAlmostEqual(j.result()['at_least_s'][1],.1)
        self.assertIsNotNone(j.first_success)
    def test_short_gate(self):
        j=Mock('C1').frame('HH',5,y=-.05).frame('HH',y=.05).frame(GG,40)
        self.assertFalse(j.success)
    def test_missing_or_wrong_support(self):
        for missing in ([None,'H'],'XH'):
            j=Mock('C1').frame(missing,6,y=-.05).frame('HH',y=.05).frame(GG,40)
            self.assertFalse(j.success)
        j=Mock('C1').frame('HH',6,y=-.05).frame('HH',y=.05).frame(['goal','X'],40)
        self.assertFalse(j.success)
    def test_indirect_through_object(self):
        j=Mock('C1')
        for y in np.linspace(-.05,.05,7):j.frame(['H',None],y=y,link=(0,1))
        j.frame(GG,31,stack=(0,1))
        self.assertTrue(j.success)
    def test_gap_and_palm_motion(self):
        for k,slip,expected in [(3,.035,True),(4,.035,False),(2,.036,False)]:
            j=Mock('C1').frame('HH',5,y=-.05).frame(['H',None],k,y=0,shift=slip).frame('HH',2,y=.05)
            j.frame(GG,32)
            self.assertEqual(j.success,expected)
    def test_lost_permanent(self):
        j=Mock('C1').frame('XX',height=-.026).frame('HH',7,y=-.06).frame('HH',y=.06).frame(GG,31)
        self.assertFalse(j.success)
        self.assertEqual(len(j.lost),2)
    def test_clock(self):
        m,s=fixture('C1')
        d=mj.MjData(m)
        j=Judge(m,s)
        j.update(d,1,True)
        self.assertEqual(j.result()['fault'],'clock')
    def test_speed_and_angular_boundaries(self):
        j=Mock('C1').frame('HH',6,y=-.05).frame('HH',y=.05)
        j.frame(GG,31,speed=.0121).frame(GG,31,spin=.221)
        self.assertFalse(j.success)
        j.frame(GG,31,speed=.012,spin=.22)
        self.assertTrue(j.success)
    def test_c2_choices_sealed_and_permanent(self):
        for i,color in enumerate(('red','blue')):
            j=Mock('C2',i).arrive(18)
            self.assertEqual(j.events(),dict(registered=False,inspect=None))
            j.frame('HH',y=-.03)
            self.assertEqual(j.events(),dict(registered=True,inspect=color))
            j.frame(['test','H'][::1-2*i],18,y=.14)
            self.assertFalse(j.first)
            j.frame(['test','H'][::1-2*i],1,y=.14)
            self.assertTrue(j.first)
            j.frame(['test','release'][::1-2*i],31,y=.14)
            self.assertTrue(j.success)
            self.assertEqual(j.events()['inspect'],color)
    def test_c2_rfid_independent(self):
        j=Mock('C2').frame('XX',19,y=-.03)
        self.assertEqual(j.events(),dict(registered=True,inspect='red'))
        self.assertEqual(j.violation['reason'],'no_valid_pair_arrival')
        j.arrive().frame(['test','H'],19,y=.14).frame(['test','release'],31,y=.14)
        self.assertFalse(j.success)
    def test_c2_simultaneous(self):
        j=Mock('C2').arrive().frame(['test','release'],31,y=.14)
        self.assertFalse(j.success)
        self.assertEqual(j.violation['reason'],'release_not_retained')
    def test_c2_wrong_color(self):
        j=Mock('C2',1).arrive().frame(['test','H'],19,y=.14).frame(['test','release'],31,y=.14)
        self.assertFalse(j.success)
    def test_c2_drop_before_receipt(self):
        j=Mock('C2').arrive().frame(['test','X'],1).frame(['test','H'],19).frame(['test','release'],31)
        self.assertFalse(j.success)
    def test_c3_replacement_first(self):
        j=Mock('C3').frame('HHX',7,y=-.14).frame('HHX',y=-.07)
        j.frame('HHH',3,y=0,brace=0).frame(['H','return','H'],7,y=.05)
        j.frame(['H','return','H'],y=.135).frame(GHG,31)
        self.assertTrue(j.success)
    def test_c3_companion_stowed_or_substituted(self):
        for mid in ['XXX','XHX']:
            j=Mock('C3').frame('HHX',7,y=-.14).frame('HHX',y=-.07).frame(mid,y=0)
            j.frame('HXH',7,y=.05).frame('HXH',y=.135).frame(GHG,31)
            self.assertFalse(j.success)
        j=Mock('C3').frame('HHX',7,y=-.14).frame('HHX',y=-.07)
        j.frame('HXH',7,y=.05).frame('HXH',y=.135).frame(['goal','goal','return'],31)
        self.assertFalse(j.success)
    def test_c4_three_distinct(self):
        for grip,ok in [('HHH',True),('HHX',False)]:
            j=Mock('C4').frame(grip,7,y=-.06).frame('HHH',y=.06).frame(['goal']*3,31)
            self.assertEqual(j.success,ok)
    def test_a_partial_order_with_legal_stack(self):
        j=Mock('A')
        a,b=j.request
        partial=['red']*a+['source']*(4-a)+['blue']*b+['source']*(4-b)
        j.frame(partial,30,stack=(2,3))
        self.assertFalse(j.first)
        j.frame(partial,1,stack=(2,3))
        self.assertTrue(j.first)
        self.assertEqual(len(j.first_ids),a+b)
        self.assertFalse(j.success)
        j.frame(['red']*4+['blue']*4,31,stack=(1,2))
        self.assertTrue(j.success)
    def test_a_wrong_or_skipped(self):
        j=Mock('A').frame(['blue']*4+['red']*4,31).frame(['red']*4+['blue']*4,31)
        self.assertFalse(j.success)
        self.assertFalse(j.first)
        self.assertEqual(j.result()['wrong'],8)
    def test_b_sequence_and_return(self):
        dest=['red','blue','source']
        j=Mock('B').frame(['red','source',None],19).frame(['red','blue',None],31)
        self.assertFalse(j.success)
        j.frame(dest,31)
        self.assertTrue(j.success)
        for early in (dest,['source','blue','source']):
            j=Mock('B').frame(early,19).frame(dest,31)
            self.assertFalse(j.success)

class PhysicsTests(unittest.TestCase):
    def test_actual_idle_replay(self):
        sig=mj.mjtState.mjSTATE_INTEGRATION
        for site in ('cedar','opal'):
            for task in plant.TASKS:
                s=plant.scene(task,9113201,13,False)
                m,d=plant.build(site,s)
                j=Judge(m,s,1)
                with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                    path=Path(tmp)
                    state=[]
                    for k in range(33):
                        mj.mj_forward(m,d)
                        j.update(d,k/60,True)
                        v=np.empty(mj.mj_stateSize(m,sig))
                        mj.mj_getState(m,d,v,sig)
                        state.append(v)
                        mj.mj_step(m,d,nstep=round(1/60/m.opt.timestep))
                    self.assertFalse(j.success)
                    self.assertIsNone(j.violation)
                    self.assertEqual(j.peak,0)
                    if task in ('A','B'):self.assertEqual(j.result()['ending'],['source']*j.n)
                    j.save(path)
                    np.savez(path/'trace.npz',state=state,clear=np.ones(len(state),bool))
                    (path/'case.json').write_text(json.dumps(dict(site=site,s=s,choice=1)))
                    row=recheck(path)
                    print('RECHECK',task,site,'ticks',row['count'],'match',row['identical'],'owner',j.result()['ending'])
                    self.assertTrue(row['identical'])
    def test_actual_source_stack(self):
        for site in ('cedar','opal'):
            s=plant.scene('A',9113202,13,True)
            # Three columns have mixed-color occupants, the fourth is also a stack.
            for i in range(4):
                base=s['parts'][i]['xyz']
                s['parts'][i+4]['xyz']=[*base[:2],base[2]+.0281]
            m,d=plant.build(site,s)
            j=Judge(m,s)
            j.update(d,0,True)
            self.assertEqual(j.result()['ending'],['source']*8)
            self.assertIsNone(j.violation)
            force=j.hist[0][1]
            direct=(force[10+j.src]>0).sum()
            self.assertEqual(direct,4)
            print('STACK',site,'direct_floor',direct,'contained',int((j.previous==j.src).sum()))
    def test_actual_footprint(self):
        for site in ('cedar','opal'):
            s=plant.scene('B',9113203,13,True)
            m,d=plant.build(site,s)
            j=Judge(m,s)
            # Manufacture a pose with body origin inside but handle over a wall.
            base=m.jnt_qposadr[m.body_jntadr[j.ids[0]]]
            x,y,l,w,z,h=j.o['bins']['red']
            d.qpos[base:base+3]=x+l/2-.002,y,z+h+.09
            mj.mj_forward(m,d)
            self.assertFalse(j.measure(d)[-1][j.b['red'],0])

if __name__=='__main__':unittest.main(verbosity=2)
