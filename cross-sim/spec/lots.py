"""工件制造单和装填指令，SI，不包含仿真器。"""
import math,random
from palette import COLORS
def lot(j,seed,novel=False):
 r=random.Random(seed);u=r.uniform;c=r.choice;f=r.sample(list(COLORS)[:8],4)
 p={};o=dict(simple=False,limit=[0,45,120,75,45][j],finish_s=2. if j==3 else 1.3)
 if j==1:
  x,y=u(.425,.465),u(-.127,-.097)
  o.update(rack=[x,y],station=[c([.420,.450,.470]),c([.098,.127])],primary=f[1],number=list(COLORS).index(f[1])+1,sequence=f[:3])
  t=c([.034,.041] if novel else [.035,.037,.039,.040]);l=c([.070,.088] if novel else [.074,.080,.084]);h=c([.148,.158] if novel else [.150,.154])
  g=u(.010,.016);dims=[];init=[]
  for i in [-1,0,1]:
   d=[c([.067,.078,.088]),u(.032,.046),u(.070,.084)] if i else [l,t,h]
   dims.append(d);init.append([x+u(-.003,.003),y+i*(g+(d[1]+t)/2),i*u(0,.026)])
  p=dict(dims=dims,init=init,ridge=novel)
 elif j==2:
  x,y=u(-.01,.01),u(-.009,.009);st=[[a+x,b+y] for a,b in ((.45,-.102),(.333,.141),(.567,.141))]
  a,b=c([(1,1),(1,2),(2,1),(2,2),(2,3),(3,2),(1,3),(3,1)])
  keys=r.sample(['yellow','cyan','purple','orange','magenta','rose','lime','azure'],8)
  o.update(primary='red',cups=['red','blue','green'],counts=[8-a-b,a,b],stations=st,parts=sorted(keys))
  cups=[[v+u(-.0025,.0025) for v in xy] for xy in st]
  pins=[[cups[0][0]+(k%4-1.5)*.061+u(-.002,.002),cups[0][1]+(k//4-.5)*.126+u(-.002,.002),u(-.035,.035)] for k in range(8)]
  p=dict(cups=cups,pins=pins,colors=keys,stem=c([[.040,.031,.066],[.042,.032,.068],[.044,.034,.070]]),kg=u(.058,.073),cap=[.016,.013,.009] if novel else [.012]*3,wall=.030 if novel else .027)
 elif j==3:
  x,y=u(.432,.482),u(-.024,.024);a=math.radians(u(-55,-35))
  dims=c([[.068,.036],[.068,.040],[.060,.044]] if novel else [[.06,.036],[.064,.04],[.068,.044]])
  o.update(primary='cyan',old='orange',socket=[x,y,.012],rack=[u(.42,.486),y+u(.166,.207),.016],recycle=[u(.41,.488),y-u(.185,.215),.006],entry=a,lock=a+math.pi/2,cap_size=dims+[.052],cap_center_height=.078,proof_force_z=2.,proof_duration=.4,proof_max_shift=.006)
  p=dict(new=[o['rack'][0]+u(-.01,.01),o['rack'][1]+u(-.01,.01),u(-.45,.45)])
 elif j==4:
  x,y=u(.427,.464),u(-.151,-.115)
  o.update(primary=f[0],tray=f[1],payload=f[2:],rack=[x,y],deck_z=.008,goal=[u(.418,.471),u(.108,.146),.004],yaw_deg=c([-16,-12,-7,0,8,14,18]))
  parts=[]
  for i,k in enumerate(c(['bb','cc'] if novel else ['bc','cb'])):
   d=u(.028,.034)
   parts.append(dict(form=k,size=[d,d if k=='c' else u(.03,.042),u(.022,.03)],kg=c([.034,.040,.047]),xy=[.063*(2*i-1)+u(-.002,.002),u(-.010,.010)]))
  p=dict(tray=[x+u(-.003,.003),y+u(-.006,.004),math.radians(u(-2,2))],clearance=c([.052,.056,.060,.064]),foot=novel,grip=[c([.048,.054,.060]),c([.036,.040] if novel else [.035,.038,.041]),c([.072,.076,.080])],parts=parts)
 return dict(task='J'+str(j),seed=seed,serial=f'J{j}-{seed}',family='variant' if novel else 'standard',order=o,parts=p,mu=.76)
