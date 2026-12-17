import cadquery as cq
w0=cq.Workplane('ZX',origin=(0,37,0))
w1=cq.Workplane('XY',origin=(0,0,87))
r=w0.sketch().segment((-87,-45),(2,-100)).segment((10,-89)).segment((14,-93)).segment((71,-59)).segment((69,-55)).segment((87,-51)).segment((84,-35)).segment((87,-35)).segment((87,50)).segment((73,50)).segment((73,58)).segment((1,100)).segment((-6,90)).segment((-10,93)).segment((-77,56)).segment((-75,50)).segment((-80,50)).segment((-80,-35)).segment((-71,-35)).close().assemble().circle(56,mode='s').finalize().extrude(-74).union(w1.workplane(offset=-174/2).moveTo(0,10).cylinder(174,26))
