import cadquery as cq
import math

plane_1 = cq.Plane(origin=(-0.07948, -0.08418, -0.49789), normal=(-0.0, 0.0, 1.0), xDir=(0.0, 1.0, -0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(-0.51564, -0.01445)
loop_1 = loop_1.threePointArc((-0.14247, -0.82352), (0.6783, -1.07161))
loop_1 = loop_1.threePointArc((0.19082, -0.33845), (0.68381, 0.42259))
loop_1 = loop_1.threePointArc((0.35224, 0.8918), (-0.1811, 0.75951))
loop_1 = loop_1.threePointArc((-0.43116, 0.40268), (-0.51564, -0.00711))
loop_1 = loop_1.close()
loop_2 = sketch_1.moveTo(0.18593, 0.42266)
loop_2 = loop_2.circle(0.14915)
sketch_1=sketch_1.add(loop_1).add(loop_2)
solid_1 = sketch_1.extrude(0.996)

result = solid_1
