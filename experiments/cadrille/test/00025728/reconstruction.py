import cadquery as cq
w0=cq.Workplane('XY',origin=(0,0,0))
r=w0.sketch().segment((-89,-67),(-69,-88)).segment((71,-88)).segment((89,-67)).segment((88,67)).segment((60,60)).segment((79,80)).segment((69,88)).segment((-71,88)).segment((-89,67)).close().assemble().finalize().extrude(-100).union(w0.workplane(offset=8/2).moveTo(0,-2.5).box(79.5,81.5,8)).union(w0.workplane(offset=100/2).moveTo(0,0).cylinder(100,10.5)).union(w0.workplane(offset=-9/2).moveTo(67,-76.5).box(2.5,7.5,6))
