import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-76))
r=w0.sketch().push([(30,0)]).rect(140,76).push([(24,5.5)]).rect(48,47,mode='s').finalize().extrude(25).union(w0.workplane(offset=119/2).moveTo(-19,-1).box(6,74,119)).union(w0.workplane(offset=153/2).moveTo(-97,0).box(6,76,153))
