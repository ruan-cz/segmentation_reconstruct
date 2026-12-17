import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,72))
r=w0.workplane(offset=-172/2).cylinder(172,19).union(w0.workplane(offset=-139/2).cylinder(139,23.5)).union(w0.sketch().circle(37).circle(17.5,mode='s').finalize().extrude(28))
