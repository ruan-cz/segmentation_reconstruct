import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,35))
w1=cq.Workplane('XY',origin=(0,0,68))
r=w0.sketch().circle(52).circle(35,mode='s').finalize().extrude(65).union(w0.sketch().circle(49).circle(28,mode='s').finalize().extrude(65)).union(w1.workplane(offset=-168/2).cylinder(168,32))
