import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-1))
r=w0.workplane(offset=-10/2).cylinder(10,100).union(w0.sketch().segment((-75,-36),(-65,-47)).segment((-58,-41)).arc((-63,-35),(-63,-28)).close().assemble().reset().face(w0.sketch().arc((-9,1),(-4,-1),(-1,-6)).segment((9,-1)).segment((0,10)).close().assemble()).reset().face(w0.sketch().segment((63,-28),(75,-38)).segment((75,-36)).segment((65,-28)).close().assemble()).finalize().extrude(12))
