import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,56))
w1=cq.Workplane('YZ',origin=(26,0,0))
r=w0.sketch().arc((-31,0),(-25,-15),(-16,-27)).segment((-16,-20)).arc((0,-29),(16,-20)).segment((16,-27)).arc((25,-17),(31,-5)).segment((25,-7)).arc((25,-6),(26,-5)).segment((31,0)).arc((25,15),(16,27)).segment((16,20)).arc((0,29),(-16,20)).segment((-16,27)).arc((-25,17),(-31,5)).segment((-25,7)).arc((-25,6),(-26,5)).close().assemble().finalize().extrude(-156).union(w0.sketch().circle(61).circle(29,mode='s').finalize().extrude(33)).union(w1.sketch().push([(0,63)]).circle(36).circle(10,mode='s').finalize().extrude(-40))
