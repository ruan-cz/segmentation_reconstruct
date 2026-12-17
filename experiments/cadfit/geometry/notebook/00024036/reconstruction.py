import cadquery as cq
import math

plane_1 = cq.Plane(origin=(0.18012, 0.03243, -0.4), normal=(-0.0, 0.0, 1.0), xDir=(0.0, 1.0, -0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(-1.03243, 0.44679)
loop_1 = loop_1.lineTo(-1.03243, -0.48654)
loop_1 = loop_1.lineTo(0.96757, -0.48654)
loop_1 = loop_1.lineTo(0.96504, 0.44679)
loop_1 = loop_1.lineTo(-1.02756, 0.44679)
loop_1 = loop_1.close()
loop_2 = sketch_1.moveTo(-0.03257, -0.02003)
loop_2 = loop_2.circle(0.26631)
sketch_1=sketch_1.add(loop_1).add(loop_2)
solid_1 = sketch_1.extrude(0.8)

plane_2 = cq.Plane(origin=(-0.4737, -0.01707, -0.4), normal=(0.0, 0.0, 1.0), xDir=(0.0, 1.0, 0.0))
sketch_2 = cq.Workplane(plane_2)
loop_1 = sketch_2.moveTo(-0.98293, 0.19297)
loop_1 = loop_1.lineTo(-0.97893, -1.14037)
loop_1 = loop_1.lineTo(1.01707, -1.1389)
loop_1 = loop_1.lineTo(1.01707, 0.19297)
loop_1 = loop_1.lineTo(-0.97926, 0.19297)
loop_1 = loop_1.close()
loop_2 = sketch_2.moveTo(0.01709, -0.67373)
loop_2 = loop_2.circle(0.26646)
sketch_2=sketch_2.add(loop_1).add(loop_2)
solid_2 = sketch_2.extrude(0.4)

result = solid_1
result = result.add(solid_2)
