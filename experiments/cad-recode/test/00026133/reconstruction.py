import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,22))
r=w0.sketch().segment((-67,55),(-66,55)).segment((-59,-41)).arc((-56,-55),(-49,-68)).segment((-46,-79)).segment((-46,-100)).segment((-3,-100)).segment((-3,-73)).arc((11,-71),(25,-64)).segment((27,-64)).segment((27,-62)).arc((56,-54),(58,-25)).segment((61,-25)).segment((67,100)).segment((-67,100)).close().assemble().push([(-40,80)]).circle(10,mode='s').push([(0,-35)]).circle(38,mode='s').push([(40,80)]).circle(10,mode='s').finalize().extrude(-44)
