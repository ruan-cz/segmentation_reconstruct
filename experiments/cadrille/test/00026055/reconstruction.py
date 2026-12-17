import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-22))
w1=cq.Workplane('ZX',origin=(0,-19,0))
r=w0.sketch().segment((-83,-49),(-67,-49)).segment((-29,-100)).segment((29,-100)).segment((67,-49)).segment((83,-49)).segment((83,49)).segment((49,60)).segment((32.5,89.5)).segment((29,100)).segment((-29,100)).segment((-67,49)).segment((-83,43.5)).close().assemble().finalize().extrude(-17).union(w1.sketch().push([(0,0)]).circle(39.5).push([(19,0.5)]).rect(11.5,17.5,mode='s').finalize().extrude(-22)).union(w1.sketch().push([(0,0.5)]).rect(59.5,33.5).finalize().extrude(38)).union(w1.workplane(offset=6/2).moveTo(0,78.5).box(1.5,7,1))
