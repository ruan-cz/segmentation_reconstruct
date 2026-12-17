import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,100,0))
r=w0.sketch().rect(60,40).push([(12,0)]).rect(34,12,mode='s').finalize().extrude(-200)
