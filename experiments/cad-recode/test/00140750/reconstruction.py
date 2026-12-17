import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-34))
r=w0.workplane(offset=13/2).moveTo(40,0).box(120,106,13).union(w0.sketch().segment((-100,-53),(-21,-53)).segment((-21,53)).segment((-55,53)).segment((-55,-29)).segment((-82,-29)).segment((-82,4)).segment((-100,4)).close().assemble().finalize().extrude(68))
