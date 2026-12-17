import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-76))
r=w0.sketch().rect(200,76.5).push([(24,5.5)]).rect(46.5,47.5,mode='s').finalize().extrude(25).union(w0.workplane(offset=119/2).moveTo(-19,0).box(6,76.5,119)).union(w0.workplane(offset=152/2).moveTo(-97,0).box(6,75.5,152))
