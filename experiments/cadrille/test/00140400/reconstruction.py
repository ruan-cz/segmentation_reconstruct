import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,21))
r=w0.workplane(offset=-121/2).cylinder(121,35).union(w0.workplane(offset=44/2).cylinder(44,8.5)).union(w0.sketch().circle(50).rect(80.5,3.5,mode='s').finalize().extrude(51)).union(w0.sketch().circle(43.5).rect(40.5,3.5).finalize().extrude(79)).union(w0.workplane(offset=79/2).box(40.5,3.5,79))
