import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,47))
w1=cq.Workplane('YZ',origin=(-14,0,0))
r=w0.sketch().segment((-100,0),(18,-87)).segment((18,87)).segment((-37,46)).segment((-49,36)).segment((-59,29)).close().assemble().push([(-37,-2)]).circle(12.5,mode='s').finalize().extrude(-94).union(w1.workplane(offset=114/2).moveTo(12,0).cylinder(114,23))
