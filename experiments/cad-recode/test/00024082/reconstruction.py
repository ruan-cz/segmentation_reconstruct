import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-35))
r=w0.sketch().segment((-69,-38),(69,-38)).segment((69,38)).segment((-69,38)).segment((-69,18)).arc((-71,11),(-69,4)).close().assemble().finalize().extrude(14).union(w0.sketch().arc((-69,38),(-98,-15),(-42,-34)).arc((-47,-14),(-37,4)).segment((-45,4)).arc((-85,-5),(-69,38)).assemble().reset().face(w0.sketch().segment((31,38),(57,-38)).segment((69,-38)).arc((100,-4),(75,37)).segment((75,38)).close().assemble()).push([(81,5)]).circle(12,mode='s').finalize().extrude(70))
