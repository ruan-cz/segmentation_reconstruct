import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,50))
r=w0.sketch().arc((-51,60),(-25,-58),(99,22)).arc((99,42),(99,60)).segment((98,60)).arc((24,10),(-50,60)).close().assemble().push([(-50,10)]).circle(15,mode='s').finalize().extrude(-100)
