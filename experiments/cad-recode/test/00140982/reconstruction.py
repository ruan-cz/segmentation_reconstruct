import cadquery as cq
w0=cq.Workplane('YZ',origin=(100,0,0))
r=w0.sketch().segment((-45,9),(-44,9)).segment((-44,-20)).segment((45,-20)).segment((44,7)).segment((-14,7)).arc((-29,20),(-45,9)).assemble().push([(13,-9)]).circle(14,mode='s').finalize().extrude(-200)
