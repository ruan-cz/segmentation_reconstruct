import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-40))
r=w0.workplane(offset=40/2).moveTo(-0,0).box(134.5,200,40).union(w0.sketch().push([(20,0)]).rect(94,200).push([(20,0)]).circle(27,mode='s').finalize().extrude(80))
