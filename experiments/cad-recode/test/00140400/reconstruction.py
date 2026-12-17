import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,21))
w1=cq.Workplane('XY',origin=(0,0,65))
r=w0.workplane(offset=-121/2).cylinder(121,35).union(w0.sketch().circle(50).push([(-10,44)]).circle(5,mode='s').push([(20,-1)]).circle(20,mode='s').finalize().extrude(79)).union(w1.workplane(offset=-165/2).cylinder(165,35))
