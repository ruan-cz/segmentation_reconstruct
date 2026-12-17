import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,44,0))
w1=cq.Workplane('XY',origin=(0,0,78))
r=w0.workplane(offset=-143/2).cylinder(143,92.5).union(w1.workplane(offset=-142/2).moveTo(0,0).cylinder(142,98)).union(w1.workplane(offset=19/2).box(19.5,196.5,19)).union(w1.workplane(offset=22/2).box(19.5,19.5,22))
