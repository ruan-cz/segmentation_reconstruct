import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,12))
r=w0.sketch().push([(0,29)]).circle(72).circle(60,mode='s').push([(0,-67)]).circle(33).circle(22,mode='s').push([(66.5,22.5)]).rect(11.5,7).finalize().extrude(-24)
