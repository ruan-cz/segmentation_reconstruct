import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-47))
w1=cq.Workplane('YZ',origin=(-46,0,0))
r=w0.sketch().segment((-100,0),(18,-87)).segment((18,87)).close().assemble().finalize().extrude(94).union(w0.sketch().segment((-91,-3),(-10,-67)).segment((25,-20)).segment((25,50)).segment((-25,50)).segment((-25,49)).segment((-27,49)).segment((-27,50)).segment((-30,50)).segment((-30,45)).segment((-36,48)).close().assemble().finalize().extrude(94)).union(w1.workplane(offset=146/2).moveTo(13,0).cylinder(146,22))
