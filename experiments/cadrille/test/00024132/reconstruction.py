import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,2))
w1=cq.Workplane('YZ',origin=(48,0,0))
r=w0.workplane(offset=-102/2).cylinder(102,21).union(w1.sketch().segment((-38,-24),(38,-24)).segment((38,70)).arc((0,100),(-38,70)).close().assemble().push([(0,62)]).circle(19.5,mode='s').push([(0,2.5)]).rect(60.5,1,mode='s').finalize().extrude(-96))
