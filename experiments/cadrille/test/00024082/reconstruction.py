import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-35))
r=w0.workplane(offset=14.5/2).moveTo(0,0).box(136.5,76.5,14.5).union(w0.workplane(offset=33/2).moveTo(0,0.5).box(54.5,5,33.5)).union(w0.sketch().segment((-55,-38),(-37,3)).segment((-40,38)).segment((-69,37)).arc((-100,1),(-55,-38)).assemble().push([(-81,6)]).circle(12.5,mode='s').reset().face(w0.sketch().segment((32,9),(56,-38)).arc((97,-17),(89,29)).segment((72,38)).segment((37,38)).close().assemble()).push([(82,5)]).circle(12,mode='s').finalize().extrude(69.5))
