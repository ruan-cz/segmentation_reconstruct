import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,20))
r=w0.sketch().segment((-100,10),(66.5,10)).segment((66.5,-23)).segment((50,-31)).segment((53,-43)).segment((100,-44)).segment((100,43.5)).segment((-67.5,43.5)).segment((-100,43)).close().assemble().push([(-75,29)]).circle(13.5,mode='s').finalize().extrude(-40)
