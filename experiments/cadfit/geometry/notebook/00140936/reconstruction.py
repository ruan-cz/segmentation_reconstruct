import cadquery as cq
import math

plane_1 = cq.Plane(origin=(0.0, 0.0, -0.46652), normal=(0.0, 0.0, 1.0), xDir=(0.0, 1.0, 0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(-0.87179, -0.17816)
loop_1 = loop_1.lineTo(-0.16268, -0.18127)
loop_1 = loop_1.lineTo(-0.16262, -0.25287)
loop_1 = loop_1.lineTo(0.41307, -0.24958)
loop_1 = loop_1.lineTo(0.41306, -0.17816)
loop_1 = loop_1.lineTo(0.86994, -0.17566)
loop_1 = loop_1.lineTo(-0.00291, 0.99607)
loop_1 = loop_1.lineTo(-0.87084, -0.17688)
loop_1 = loop_1.close()
sketch_1=sketch_1.add(loop_1)
solid_1 = sketch_1.extrude(0.933)

result = solid_1
