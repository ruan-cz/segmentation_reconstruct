import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-12))
r=w0.sketch().arc((-33,-37),(13,-98),(10,-22)).arc((11,-31),(10,-40)).arc((11,-86),(-20,-51)).arc((-28,-46),(-33,-37)).assemble().reset().face(w0.sketch().arc((-32,-35),(-22,-30),(-11,-33)).arc((0,-33),(10,-37)).arc((11,-37),(11,-36)).arc((0,100),(-11,-36)).close().assemble()).push([(0,27)]).circle(61,mode='s').finalize().extrude(24)
