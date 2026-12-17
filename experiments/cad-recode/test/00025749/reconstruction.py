import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,100,0))
r=w0.sketch().segment((-30,-20),(30,-20)).segment((30,-6)).segment((23,-6)).arc((18,-10),(15,-6)).segment((-6,-6)).segment((-6,6)).segment((15,6)).arc((18,9),(23,6)).segment((30,6)).segment((30,20)).segment((16,20)).arc((15,19),(15,20)).segment((-30,20)).close().assemble().push([(8,-17)]).circle(2,mode='s').finalize().extrude(-200)
