import cadquery as cq
w0=cq.Workplane('YZ',origin=(31,0,0))
w1=cq.Workplane('YZ',origin=(16,0,0))
r=w0.sketch().circle(100).circle(80,mode='s').circle(31).finalize().extrude(-62.5).union(w1.workplane(offset=-29/2).cylinder(29,74.5)).union(w1.workplane(offset=-4/2).box(50.5,49.5,4))
