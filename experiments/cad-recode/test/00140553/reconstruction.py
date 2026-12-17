import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,-41,0))
w1=cq.Workplane('XY',origin=(0,0,44))
r=w0.sketch().segment((37,-62),(96,-93)).segment((100,-86)).segment((47,-57)).segment((47,58)).segment((100,87)).segment((96,93)).segment((47,67)).segment((47,62)).segment((37,63)).close().assemble().finalize().extrude(82).union(w1.workplane(offset=-144/2).moveTo(0,-13.5).box(68,29,144))
