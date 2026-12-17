import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,26))
w1=cq.Workplane('ZX',origin=(0,-44,0))
r=w0.sketch().circle(95).circle(91,mode='s').finalize().extrude(-80).union(w0.workplane(offset=54/2).cylinder(54,94)).union(w1.workplane(offset=109/2).cylinder(109,100))
