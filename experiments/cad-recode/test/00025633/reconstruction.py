import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,16,0))
w1=cq.Workplane('XY',origin=(0,0,2))
r=w0.sketch().arc((-44,-40),(-58,-88),(-7,-87)).arc((24,-63),(39,-27)).segment((64,32)).segment((10,53)).segment((-13,-16)).arc((-33,-31),(-44,-40)).assemble().push([(-33,-69)]).circle(13,mode='s').finalize().extrude(-31).union(w1.sketch().push([(68,0)]).circle(32).circle(14,mode='s').finalize().extrude(62))
