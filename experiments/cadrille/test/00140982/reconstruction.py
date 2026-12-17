import cadquery as cq
w0=cq.Workplane('YZ',origin=(100,0,0))
r=w0.sketch().segment((-44,-20),(44,-20)).segment((44,7)).segment((-15,7)).arc((-31,20),(-44,7)).close().assemble().push([(-9,6)]).rect(8,2).push([(0,-6.5)]).circle(4.5).push([(29,-9)]).rect(6,10.5).finalize().extrude(-200)
