import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-1))
r=w0.workplane(offset=-10/2).cylinder(10,100).union(w0.sketch().push([(-67,-39)]).circle(8.5).push([(0,0.5)]).rect(17.5,5.5).push([(67,-39)]).rect(16.5,6).push([(0,79)]).rect(16.5,19.5).finalize().extrude(12)).union(w0.workplane(offset=12/2).box(10.5,7.5,12))
