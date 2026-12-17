import cadquery as cq
import math


# Revolve operation 1
plane_1 = cq.Plane(origin=(0.0, -0.0, 0.0), normal=(0.0, 1.0, 0.0), xDir=(1.0, 0.0, 0.0))
sketch_1 = cq.Workplane(plane_1)
sketch_1 = sketch_1.moveTo(-1.0, 0.1125)
sketch_1 = sketch_1.lineTo(-0.00235, 0.1125)
sketch_1 = sketch_1.lineTo(-0.0875, -0.1125)
sketch_1 = sketch_1.threePointArc((-0.08661, -0.07913), (-0.0877, -0.04853))
sketch_1 = sketch_1.threePointArc((-0.0866, -0.01665), (-0.08768, 0.01249))
sketch_1 = sketch_1.lineTo(-1.0, 0.01399)
sketch_1 = sketch_1.lineTo(-1.0, 0.11101)
sketch_1 = sketch_1.close()
solid_revolve_1 = sketch_1.revolve(angleDegrees=360.0, axisStart=(-0.001, 0.052, 0.001), axisEnd=(-0.001, 1.0519999999999998, 0.001))

result = solid_revolve_1