import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,57))
w1=cq.Workplane('ZX',origin=(0,-27,0))
r=w0.workplane(offset=-157/2).cylinder(157,25.5).union(w0.workplane(offset=-117/2).cylinder(117,29.5)).union(w0.workplane(offset=-10/2).cylinder(10,61)).union(w1.workplane(offset=71/2).moveTo(77,0).cylinder(71,21.5)).union(w1.workplane(offset=6/2).moveTo(97.5,0.5).box(5.5,1,1))
