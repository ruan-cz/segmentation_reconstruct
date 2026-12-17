import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,42,0))
r=w0.sketch().segment((-100,-75),(-96,-85)).segment((-90,-91)).segment((19,-36)).segment((100,10)).segment((96,49.5)).segment((99,90)).segment((88.5,91)).segment((82,9)).segment((17,-28)).segment((-19,-43)).segment((-19,11)).segment((-33.5,8)).segment((-33.5,-56)).segment((-63,-73)).segment((-83,-61.5)).segment((-83,91)).segment((-100,91)).close().assemble().finalize().extrude(-84)
