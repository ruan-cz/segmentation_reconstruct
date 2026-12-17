import cadquery as cq
import math

# Plane definition from JSON
origin = (0.0, 0.0, -0.0)
normal = (0.0, 0.0, 1.0)
xdir = (0.0, 1.0, 0.0)
plane_1 = cq.Plane(origin=origin, normal=normal, xDir=xdir)
sketch_1 = cq.Workplane(plane_1)

sketch_1 = sketch_1.moveTo(-0.00093, -0.31144)
sketch_1 = sketch_1.lineTo(0.30575, -0.31061)
sketch_1 = sketch_1.lineTo(0.30544, -0.1576)
sketch_1 = sketch_1.lineTo(0.80088, -0.1576)
sketch_1 = sketch_1.lineTo(0.8011, -0.31144)
sketch_1 = sketch_1.lineTo(0.9999, -0.31144)
sketch_1 = sketch_1.lineTo(0.9999, 0.31144)
sketch_1 = sketch_1.lineTo(0.80124, 0.31058)
sketch_1 = sketch_1.lineTo(0.80098, 0.12758)
sketch_1 = sketch_1.lineTo(0.30555, 0.12758)
sketch_1 = sketch_1.lineTo(0.30579, 0.23234)
sketch_1 = sketch_1.threePointArc((0.30553, 0.26419), (0.30502, 0.29267))
sketch_1 = sketch_1.lineTo(-0.00142, 0.29268)
sketch_1 = sketch_1.lineTo(-0.00093, -0.31144)
sketch_1 = sketch_1.close()
result = sketch_1.revolve(angleDegrees=360.0, axisStart=(0.0, -0.004, 0.001), axisEnd=(0.001, -1.004, 0.001))
