import cadquery as cq
import math

plane_1 = cq.Plane(origin=(-0.01195, 0.01254, -0.0125), normal=(0.0, -0.0, -1.0), xDir=(0.0, -1.0, 0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(0.01254, -0.01195)
loop_1 = loop_1.circle(0.99998)
sketch_1=sketch_1.add(loop_1)
solid_1 = sketch_1.extrude(0.1)

plane_2 = cq.Plane(origin=(0.05041, -0.03721, -0.0175), normal=(-0.0, -0.0, 1.0), xDir=(-0.0, 1.0, 0.0))
sketch_2 = cq.Workplane(plane_2)
loop_1 = sketch_2.moveTo(-0.34412, -0.6099)
loop_1 = loop_1.circle(0.08706)
sketch_2=sketch_2.add(loop_1)
solid_2 = sketch_2.extrude(0.13)

plane_3 = cq.Plane(origin=(0.05041, -0.03721, -0.0175), normal=(-0.0, -0.0, 1.0), xDir=(-0.0, 1.0, 0.0))
sketch_3 = cq.Workplane(plane_3)
loop_1 = sketch_3.moveTo(-0.34398, 0.71081)
loop_1 = loop_1.circle(0.08706)
sketch_3=sketch_3.add(loop_1)
solid_3 = sketch_3.extrude(0.13)

plane_4 = cq.Plane(origin=(0.05041, -0.03721, -0.0175), normal=(-0.0, -0.0, 1.0), xDir=(-0.0, 1.0, 0.0))
sketch_4 = cq.Workplane(plane_4)
loop_1 = sketch_4.moveTo(0.79972, 0.05034)
loop_1 = loop_1.circle(0.08706)
sketch_4=sketch_4.add(loop_1)
solid_4 = sketch_4.extrude(0.13)

plane_5 = cq.Plane(origin=(0.05041, -0.03721, -0.0175), normal=(-0.0, -0.0, 1.0), xDir=(-0.0, 1.0, 0.0))
sketch_5 = cq.Workplane(plane_5)
loop_1 = sketch_5.moveTo(0.03722, 0.05034)
loop_1 = loop_1.circle(0.08706)
sketch_5=sketch_5.add(loop_1)
solid_5 = sketch_5.extrude(0.13)

result = solid_1
result = result.add(solid_2)
result = result.add(solid_3)
result = result.add(solid_4)
result = result.add(solid_5)
