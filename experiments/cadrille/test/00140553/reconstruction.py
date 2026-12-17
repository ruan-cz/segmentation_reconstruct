import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,41,0))
w1=cq.Workplane('ZX',origin=(0,0,0))
r=w0.sketch().segment((37,-63),(96,-94)).segment((100,-86)).segment((47,-50)).segment((47,63)).segment((39,63)).segment((37,-56)).close().assemble().reset().face(w0.sketch().segment((56,71),(62,66)).segment((100,86)).segment((97,93)).close().assemble()).finalize().extrude(-82.5).union(w1.workplane(offset=-28/2).moveTo(-29.5,0).box(141.5,69,28)).union(w1.workplane(offset=2/2).moveTo(97,88.5).box(2,9,1))
