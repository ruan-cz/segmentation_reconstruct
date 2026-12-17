import cadquery as cq
w0=cq.Workplane('YZ',origin=(-21,0,0))
w1=cq.Workplane('XY',origin=(0,0,43))
r=w0.sketch().segment((-38,-24),(38,-24)).segment((38,66)).segment((37,66)).arc((0,100),(-37,66)).segment((-38,66)).close().assemble().push([(0,62)]).circle(19,mode='s').finalize().extrude(-27).union(w0.sketch().push([(0,38)]).rect(76,64).circle(16,mode='s').finalize().extrude(69)).union(w1.workplane(offset=-143/2).cylinder(143,22))
