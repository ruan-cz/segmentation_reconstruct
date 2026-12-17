import cadquery as cq
w0=cq.Workplane('YZ',origin=(-53,0,0))
r=w0.workplane(offset=-44/2).cylinder(44,31).union(w0.sketch().circle(100).push([(-56,-36)]).circle(20.5,mode='s').push([(0,75)]).circle(18.5,mode='s').push([(61,-39)]).rect(34.5,41,mode='s').finalize().extrude(50)).union(w0.workplane(offset=150/2).cylinder(150,31))
