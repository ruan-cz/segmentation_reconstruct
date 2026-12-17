import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,34))
r=w0.workplane(offset=-134/2).cylinder(134,32.5).union(w0.workplane(offset=34/2).cylinder(34,36)).union(w0.workplane(offset=34/2).cylinder(34,9.5)).union(w0.sketch().circle(52).circle(28.5,mode='s').finalize().extrude(66)).union(w0.workplane(offset=66/2).box(10.5,10.5,66))
