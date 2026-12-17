import cadquery as cq
import math

plane_1 = cq.Plane(origin=(0.01828, -0.00511, 0.95761), normal=(0.0, -0.0, -1.0), xDir=(0.0, -1.0, 0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(-0.0051, 0.01829)
loop_1 = loop_1.circle(0.50313)
sketch_1=sketch_1.add(loop_1)
solid_1 = sketch_1.extrude(0.75)

plane_2 = cq.Plane(origin=(0.0, 0.0, -0.96), normal=(0.0, 0.0, 1.0), xDir=(0.0, 1.0, 0.0))
sketch_2 = cq.Workplane(plane_2)
loop_1 = sketch_2.moveTo(0.0, 2e-05)
loop_1 = loop_1.circle(0.35216)
sketch_2=sketch_2.add(loop_1)
solid_2 = sketch_2.extrude(1.17)

plane_3 = cq.Plane(origin=(-0.00066, -0.01338, 0.25), normal=(0.0, 0.0, 1.0), xDir=(0.0, 1.0, 0.0))
sketch_3 = cq.Workplane(plane_3)
loop_1 = sketch_3.moveTo(0.01338, -0.00066)
loop_1 = loop_1.circle(0.46558)
sketch_3=sketch_3.add(loop_1)
solid_3 = sketch_3.extrude(0.75)

plane_4 = cq.Plane(origin=(0.00037, -0.02121, 0.22), normal=(-0.0, -0.0, -1.0), xDir=(0.0, -1.0, 0.0))
sketch_4 = cq.Workplane(plane_4)
loop_1 = sketch_4.moveTo(-0.02121, 0.00037)
loop_1 = loop_1.circle(0.31463)
sketch_4=sketch_4.add(loop_1)
solid_4 = sketch_4.extrude(1.22)

plane_5 = cq.Plane(origin=(0.0, 0.0, 0.21), normal=(0.0, 0.0, 1.0), xDir=(0.0, 1.0, 0.0))
sketch_5 = cq.Workplane(plane_5)
loop_1 = sketch_5.moveTo(0.0, -0.0)
loop_1 = loop_1.circle(0.50311)
sketch_5=sketch_5.add(loop_1)
solid_5 = sketch_5.extrude(0.75)

plane_6 = cq.Plane(origin=(0.0, 0.0, -0.96), normal=(0.0, 0.0, 1.0), xDir=(0.0, 1.0, 0.0))
sketch_6 = cq.Workplane(plane_6)
loop_1 = sketch_6.moveTo(1e-05, -1e-05)
loop_1 = loop_1.circle(0.35213)
sketch_6=sketch_6.add(loop_1)
solid_6 = sketch_6.extrude(1.17)

result = solid_1
result = result.add(solid_2)
result = result.add(solid_3)
result = result.add(solid_4)
result = result.add(solid_5)
result = result.add(solid_6)
