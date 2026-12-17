import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,13,0))
r=w0.sketch().rect(200,101).push([(47,22)]).rect(61.5,26.5,mode='s').finalize().extrude(-26)
