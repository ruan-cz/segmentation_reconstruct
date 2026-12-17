import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,100))
r=w0.sketch().segment((-51,-13),(51,-13)).segment((51,13)).segment((23,13)).arc((17,-4),(10,13)).segment((-51,13)).close().assemble().push([(-41.5,-0.5)]).rect(9,7,mode='s').push([(27,1)]).circle(2,mode='s').push([(37,0)]).circle(2,mode='s').finalize().extrude(-200)
