"""Public empty-workspace xArm + XHand model. Metres, radians, seconds."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from functools import lru_cache

HERE=Path(__file__).resolve().parent
HZ=600
PALM='right_hand_link'
DOWN=np.array([[-1.,0,0],[0,0,-1],[0,-1,0]])
HAND=np.array([1.75,.2,.35,0,.45,.35,.45,.35,.45,.35,.45,.35])
def s(x):return ' '.join(str(float(a)) for a in x)
def quat(R):return s(np.roll(Rot.from_matrix(R).as_quat(),1))
def rz(a):return Rot.from_rotvec([0,0,a]).as_matrix()
def rx(a):return Rot.from_rotvec([a,0,0]).as_matrix()
def ry(a):return Rot.from_rotvec([0,a,0]).as_matrix()

@lru_cache
def template():
    root=ET.fromstring(f'''<mujoco model="xarm7_xhand_sim">
    <compiler angle="radian" balanceinertia="true" inertiafromgeom="auto"/>
    <option timestep="{1/HZ}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="50" tolerance="1e-10" gravity="0 0 -9.81"/>
    <default><geom condim="4" friction=".65 .002 .0001" solref=".004 1" solimp=".95 .99 .001" rgba=".53 .55 .58 1"/>
    <joint solreflimit=".004 1" solimplimit=".95 .99 .001"/></default>
    <asset/><worldbody>
    <geom name="table" type="box" pos=".53 0 -.03" size=".43 .55 .03"/>
    </worldbody><contact/><actuator/></mujoco>''')
    bodies={'world':root.find('worldbody')}
    for part in ['original','hand']:
        ishand=part=='hand'
        base=HERE/'assets'/part
        source=ET.parse(next(base.glob('*.urdf')))
        links={v.get('name'):v for v in source.findall('link')}
        first=ET.fromstring('<joint type="fixed"><parent link="xhand_xarm_90_degree_mount"/><child link="right_hand_link"/><origin xyz=".085 .07 .039" rpy="-3.141592653589679 -1.5700000000002663 -3.140796326384804"/></joint>' if ishand else '<joint type="fixed"><parent link="world"/><child link="link_base"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>')
        for j in [first]+source.findall('joint'):
            name=j.find('child').get('link')
            if not ishand and name==PALM:break
            link=links[name]
            parent=bodies[j.find('parent').get('link')]
            org=j.find('origin')
            b=bodies[name]=ET.SubElement(parent,'body',name=name,pos=org.get('xyz'),quat=quat(Rot.from_euler('xyz',np.fromstring(org.get('rpy'),sep=' ')).as_matrix()),gravcomp='1')
            if not ishand and j.get('type')!='fixed':
                import json
                a=json.loads((HERE/'factory.json').read_text())[j.get('name')]
                b.set('pos',s([a[u] for u in 'xyz']))
                b.set('quat',quat(Rot.from_euler('xyz',[a[u] for u in ('roll','pitch','yaw')]).as_matrix()))
            if j.get('type')!='fixed':
                lim=j.find('limit')
                rng=lim.get('lower')+' '+lim.get('upper')
                effort=lim.get('effort')
                k=len(root.find('actuator'))
                kp,kd,mass=([2600,3000,2100,2000,700,700,500][k],[92,110,70,60,18,18,11][k],.045 if k<4 else .012) if not ishand else ((9,.105,.00032) if float(effort)<1 else (17,.20,.0006))
                ET.SubElement(b,'joint',name=j.get('name'),axis=j.find('axis').get('xyz'),range=rng,armature=str(mass))
                ET.SubElement(root.find('actuator'),'position',name=j.get('name'),joint=j.get('name'),kp=str(kp),kv=str(kd),ctrlrange=rng,forcerange='-'+effort+' '+effort)
            if name.endswith('_tip') or name.endswith('ee_link') or name=='link_eef':continue
            inert=link.find('inertial')
            if inert is None:
                inert=ET.fromstring('<inertial><origin xyz=".051 .035 .038"/><mass value=".289"/><inertia ixx=".0003" iyy=".0003" izz=".0003" ixy="0" ixz="0" iyz="0"/></inertial>')
            inertia=inert.find('inertia')
            ET.SubElement(b,'inertial',pos=inert.find('origin').get('xyz'),mass=inert.find('mass').get('value'),fullinertia=' '.join(inertia.get('i'+v) for v in ('xx','yy','zz','xy','xz','yz')))
            mesh=link.find('collision/geometry/mesh')
            ET.SubElement(root.find('asset'),'mesh',name=name,file=str(base/mesh.get('filename')),scale=mesh.get('scale','1 1 1'),maxhullvert='128')
            ET.SubElement(b,'geom',pos=link.find('collision/origin').get('xyz'),name='adapter' if 'mount' in name else name,type='mesh',mesh=name,priority='2' if ishand else '0',rgba='.3 .36 .45 1' if ishand else '.75 .77 .79 1')
    # Adjacent wrist mount is fixed. Casing intersects only where bolted together.
    for a,b in [('link_base','link1'),(PALM,'right_hand_index_rota_link1'),('link6',PALM),('link_base','link2'),('link5','link7')]:
        ET.SubElement(root.find('contact'),'exclude',body1=a,body2=b)
    return ET.tostring(root,encoding='unicode')

def model(extra=''):
    return mj.MjModel.from_xml_string(template().replace('</worldbody>',extra+'</worldbody>'))

class Robot:
    def __init__(self):
        self.m=model()
        self.d=mj.MjData(self.m)
        self.idx=self.m.body(PALM).id
        self.lo,self.hi=self.m.jnt_range.T
        self.j=np.empty((6,19))
    def fk(self,q,name=PALM):
        d=self.d
        d.qpos[:len(q)]=q
        mj.mj_kinematics(self.m,d)
        i=self.m.body(name).id
        return d.xpos[i].copy(),d.xmat[i].reshape(3,3).copy()
    def ik(self,pos,R,seed):
        m,d,i,J=self.m,self.d,self.idx,self.j
        q=d.qpos[:7]
        q[:]=seed[:7]
        for _ in range(60):
            mj.mj_kinematics(m,d)
            e=np.r_[pos-d.xpos[i],Rot.from_matrix(R@d.xmat[i].reshape(3,3).T).as_rotvec()]
            if e@e<1e-16:break
            mj.mj_comPos(m,d)
            mj.mj_jacBody(m,d,J[:3],J[3:],i)
            A=J[:,:7]
            step=A.T@np.linalg.solve(A@A.T+1e-6*np.eye(6),e)
            q[:]=np.clip(q+step/max(1.,np.max(abs(step))/.25),self.lo[:7]+.0001,self.hi[:7]-.0001)
        return q.copy()
    def check(self,q):
        self.d.qpos[:]=q
        mj.mj_forward(self.m,self.d)
        return [(self.m.geom(c.geom1).name,self.m.geom(c.geom2).name,round(float(c.dist*1000),3)) for c in self.d.contact]
    def home(self):
        return np.array([-0.1527908048159636, 0.1362774310959555, -0.42514705408551057, 1.2607272332292272, 0.06201428869007627, 1.1382862328200194, -2.1705261267040243, 1.75, 0.2, 0.35, 0.0, 0.45, 0.35, 0.45, 0.35, 0.45, 0.35, 0.45, 0.35])

if __name__=='__main__':
    r=Robot()
    q=r.home()
    print(q,r.fk(q),r.check(q))
    for y in [-.24,-.12,0,.12]:
        for z in [.13,.31]:
            p=np.array([.45,y,z])
            a=r.ik(p,DOWN,q)
            print(y,z,a.round(3),r.fk(a)[0]-p,r.check(np.r_[a,HAND]))
    for i in range(r.m.ngeom):
        g=r.m.geom(i)
        print(g.name, np.round(1000*(r.d.geom_xpos[i]-r.d.xpos[r.idx])),g.size.round(3))
