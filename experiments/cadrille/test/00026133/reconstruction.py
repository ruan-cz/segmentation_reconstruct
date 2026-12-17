import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,22))
r=w0.sketch().segment((-67,59),(-59,-41)).segment((-60,-51)).segment((-50,-68)).segment((-46,-76)).segment((-46,-100)).segment((46,-100)).segment((46,-73)).segment((60,-49)).segment((67,50)).segment((67,100)).segment((-67,100)).close().assemble().push([(-40,80)]).rect(17.5,17.5,mode='s').push([(0,-35)]).circle(38.5,mode='s').push([(0,-87)]).rect(6,23.5,mode='s').push([(40,80)]).rect(16.5,17.5,mode='s').finalize().extrude(-44)
