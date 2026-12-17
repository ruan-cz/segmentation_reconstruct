import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-57))
r=w0.sketch().circle(100).circle(22,mode='s').finalize().extrude(-44).union(w0.sketch().circle(57.5).circle(21.5,mode='s').finalize().extrude(129)).union(w0.sketch().circle(43).circle(22,mode='s').finalize().extrude(157))
