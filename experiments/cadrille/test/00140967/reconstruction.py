import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,18))
r=w0.sketch().segment((-100,-42),(-91,-50)).segment((-89,-51)).segment((91,-51)).segment((100,-42)).segment((100,51)).segment((91,51)).segment((91,-42)).segment((-80,-42)).segment((-91,-36)).segment((-91,51)).segment((-100,50)).close().assemble().push([(0,-46.5)]).rect(162.5,6).finalize().extrude(-36)
