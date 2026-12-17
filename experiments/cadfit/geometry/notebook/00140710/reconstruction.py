import cadquery as cq
import math

# Plane definition from JSON
origin = (-0.0, 0.0, 0.0)
normal = (1.0, 0.0, 0.0)
xdir = (0.0, -1.0, 0.0)
plane_1 = cq.Plane(origin=origin, normal=normal, xDir=xdir)
sketch_1 = cq.Workplane(plane_1)

sketch_1 = sketch_1.moveTo(0.00078, 1.0)
sketch_1 = sketch_1.lineTo(-0.32417, 0.99764)
sketch_1 = sketch_1.lineTo(-0.32707, -0.29087)
sketch_1 = sketch_1.threePointArc((-0.33045, -0.30504), (-0.33744, -0.31608))
sketch_1 = sketch_1.lineTo(-0.34416, -0.32654)
sketch_1 = sketch_1.threePointArc((-0.37492, -0.34673), (-0.413, -0.35077))
sketch_1 = sketch_1.lineTo(-0.51892, -0.35147)
sketch_1 = sketch_1.lineTo(-0.51595, -0.93378)
sketch_1 = sketch_1.threePointArc((-0.48144, -0.96832), (-0.44963, -0.99995))
sketch_1 = sketch_1.lineTo(-0.31208, -1.0)
sketch_1 = sketch_1.lineTo(-0.30987, -0.67568)
sketch_1 = sketch_1.lineTo(0.00078, -0.67568)
sketch_1 = sketch_1.lineTo(0.00078, 1.0)
sketch_1 = sketch_1.close()
result = sketch_1.revolve(angleDegrees=360.0, axisStart=(0.002, -0.123, 0.001), axisEnd=(0.002, 0.877, 0.001))
