import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-22))
r=w0.sketch().push([(-69,0)]).rect(62,39.5).circle(4,mode='s').push([(70.5,0)]).rect(59,39.5).push([(70,0)]).rect(18.5,6.5,mode='s').finalize().extrude(10).union(w0.sketch().segment((-45,-19),(44.5,-20)).segment((45,20)).segment((38,20)).segment((38,-6.5)).segment((-38,-6.5)).segment((-38,20)).segment((-44.5,19)).close().assemble().finalize().extrude(44.5))
