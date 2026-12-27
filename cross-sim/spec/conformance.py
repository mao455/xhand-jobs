from lots import lot
import station,numpy as np
for i in range(1,5):
 for v in [False,True]:
  s=lot(i,70694+i,v)
  m,d=station.build(s)
  assert m.nu==19 and np.allclose(d.qpos[:19],d.ctrl)
  assert abs(1/(60*m.opt.timestep)-round(1/(60*m.opt.timestep)))<1e-9
  for name in [['book1'],['pin7','cup2'],['old','new'],['carrier','part0']][i-1]:m.body(name)
  for name in [['file1'],['base1','stem6'],['keeper1','new_ear1','seat_floor'],['deck','grip','platform']][i-1]:m.geom(name)
  rgb,z=station.capture(m,d,0,523)
  assert rgb.shape==(2,320,336,3) and rgb.dtype==np.uint8 and z.shape==rgb.shape[:3] and z.dtype==np.float32
  assert np.isfinite(z).all() and min((z>0).sum((1,2)))>5000
  print(i,v,m.ngeom,m.nq,m.opt.timestep)
