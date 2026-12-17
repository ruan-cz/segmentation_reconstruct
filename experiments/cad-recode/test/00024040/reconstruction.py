import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,20))
r=w0.sketch().segment((-100,10),(-64,10)).segment((-64,18)).arc((-87,28),(-64,38)).segment((-64,43)).segment((-100,43)).close().assemble().reset().face(w0.sketch().segment((-63,10),(67,10)).segment((67,-23)).segment((50,-27)).segment((50,-35)).segment((54,-35)).segment((53,-43)).segment((100,-43)).segment((100,43)).segment((-63,43)).close().assemble()).finalize().extrude(-40)
