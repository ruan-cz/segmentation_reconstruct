import cadquery as cq
w0=cq.Workplane('YZ',origin=(31,0,0))
w1=cq.Workplane('YZ',origin=(-13,0,0))
r=w0.sketch().circle(100).circle(80,mode='s').finalize().extrude(-62).union(w0.sketch().segment((-71,-54),(-54,-59)).segment((-54,-61)).segment((-48,-61)).segment((33,-84)).segment((40,-61)).segment((71,-61)).segment((71,54)).segment((54,59)).segment((54,61)).segment((48,61)).segment((-33,84)).segment((-40,61)).segment((-71,61)).segment((-71,-5)).segment((-69,-5)).segment((-69,-11)).segment((-71,-11)).close().assemble().finalize().extrude(-15)).union(w1.workplane(offset=29/2).cylinder(29,90))
