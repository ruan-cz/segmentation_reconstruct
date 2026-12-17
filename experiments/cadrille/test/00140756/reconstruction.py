import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,12))
r=w0.sketch().segment((-59,-36),(49,-47)).arc((79,-39),(99,-7)).arc((82,36),(37,45)).segment((-59,36)).arc((-100,0),(-59,-36)).assemble().push([(-63,0)]).circle(24,mode='s').finalize().extrude(-24)
