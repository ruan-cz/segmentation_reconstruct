import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,16,0))
w1=cq.Workplane('XY',origin=(0,0,2))
r=w0.sketch().arc((-43,-40),(-56,-91),(-4,-84)).segment((24,-63)).segment((63,28)).segment((20,51)).segment((-10,-7)).close().assemble().push([(-33,-69)]).circle(13.5,mode='s').finalize().extrude(-32).union(w1.sketch().push([(66,0)]).circle(32).circle(14,mode='s').finalize().extrude(62))
