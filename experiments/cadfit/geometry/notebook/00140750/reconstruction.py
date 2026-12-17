import cadquery as cq
import math

plane_1 = cq.Plane(origin=(-0.53379, -0.1137, -0.34437), normal=(-0.0, 0.0, 1.0), xDir=(0.0, 1.0, -0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(-0.4141, 0.46621)
loop_1 = loop_1.lineTo(-0.4141, -0.32206)
loop_1 = loop_1.lineTo(0.6415, -0.32206)
loop_1 = loop_1.lineTo(0.6415, 0.02018)
loop_1 = loop_1.lineTo(-0.17055, 0.02018)
loop_1 = loop_1.lineTo(-0.17055, 0.28945)
loop_1 = loop_1.lineTo(0.14953, 0.28945)
loop_1 = loop_1.lineTo(0.14953, 0.46621)
loop_1 = loop_1.lineTo(-0.41, 0.46621)
loop_1 = loop_1.close()
sketch_1=sketch_1.add(loop_1)
solid_1 = sketch_1.extrude(0.689)

plane_2 = cq.Plane(origin=(-0.35, -0.00462, -0.27192), normal=(1.0, -0.0, 0.0), xDir=(-0.0, -1.0, 0.0))
sketch_2 = cq.Workplane(plane_2)
loop_1 = sketch_2.moveTo(0.52318, 0.07245)
loop_1 = loop_1.lineTo(0.52318, -0.0653)
loop_1 = loop_1.lineTo(-0.53242, -0.0653)
loop_1 = loop_1.lineTo(-0.53242, 0.07245)
loop_1 = loop_1.lineTo(0.51318, 0.07245)
loop_1 = loop_1.close()
sketch_2=sketch_2.add(loop_1)
solid_2 = sketch_2.extrude(1.35)

result = solid_1
result = result.add(solid_2)
