import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,50))
r=w0.sketch().arc((-83,48),(-99,0),(-69,-39)).arc((-10,-60),(50,-43)).arc((88,-1),(100,60)).segment((59,18)).arc((0,14),(-39,37)).segment((-50,60)).segment((-62,60)).close().assemble().push([(-50,10)]).circle(15.5,mode='s').finalize().extrude(-100)
