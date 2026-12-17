import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,37,0))
r=w0.sketch().circle(90).circle(55.5,mode='s').finalize().extrude(-74).union(w0.sketch().segment((-87,-50),(-77,-56.5)).segment((0,-100)).segment((87,-50)).segment((87,50)).segment((0,100)).segment((-87,50)).close().assemble().circle(55.5,mode='s').finalize().extrude(-62.5))
