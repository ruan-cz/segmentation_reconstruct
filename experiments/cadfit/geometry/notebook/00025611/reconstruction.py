import cadquery as cq
import math

# Plane definition from JSON
origin = (-0.0, 0.0, 0.0)
normal = (1.0, 0.0, 0.0)
xdir = (0.0, -1.0, 0.0)
plane_1 = cq.Plane(origin=origin, normal=normal, xDir=xdir)
sketch_1 = cq.Workplane(plane_1)

sketch_1 = sketch_1.moveTo(1e-05, -0.9997)
sketch_1 = sketch_1.threePointArc((-0.66795, -0.74406), (-0.99674, -0.07712))
sketch_1 = sketch_1.lineTo(-0.9625, -0.06923)
sketch_1 = sketch_1.lineTo(-0.93458, -0.04872)
sketch_1 = sketch_1.lineTo(-0.91703, -0.01971)
sketch_1 = sketch_1.lineTo(-0.91095, 0.01106)
sketch_1 = sketch_1.lineTo(-0.92348, 0.03858)
sketch_1 = sketch_1.lineTo(-0.94358, 0.05986)
sketch_1 = sketch_1.lineTo(-0.96918, 0.07319)
sketch_1 = sketch_1.lineTo(-0.99682, 0.07778)
sketch_1 = sketch_1.threePointArc((-0.68929, 0.72433), (1e-05, 0.99971))
sketch_1 = sketch_1.lineTo(1e-05, -0.9997)
sketch_1 = sketch_1.close()
result = sketch_1.revolve(angleDegrees=360.0, axisStart=(0.001, 0.002, 0.001), axisEnd=(0.001, 1.0019999999999998, 0.001))
