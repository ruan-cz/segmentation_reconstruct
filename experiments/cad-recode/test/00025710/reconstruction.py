import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,-22))
r=w0.sketch().rect(200,40).push([(-78,-1)]).circle(5,mode='s').push([(78,1)]).circle(6,mode='s').finalize().extrude(10).union(w0.sketch().segment((-45,-19),(45,-20)).segment((45,19)).segment((38,20)).segment((38,-7)).segment((-38,-6)).segment((-38,20)).segment((-45,20)).close().assemble().finalize().extrude(45))
