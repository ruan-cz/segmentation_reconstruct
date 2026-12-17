import cadquery as cq
import math

plane_1 = cq.Plane(origin=(0.16904, 0.17096, 0.2), normal=(0.0, 0.0, -1.0), xDir=(0.0, -1.0, -0.0))
sketch_1 = cq.Workplane(plane_1)
loop_1 = sketch_1.moveTo(0.60429, -0.43096)
loop_1 = loop_1.lineTo(0.60429, -0.83096)
loop_1 = loop_1.lineTo(-0.26237, -0.83096)
loop_1 = loop_1.lineTo(-0.26237, 1.16904)
loop_1 = loop_1.lineTo(0.07096, 1.16904)
loop_1 = loop_1.lineTo(0.07096, -0.49763)
loop_1 = loop_1.lineTo(0.40429, -0.49763)
loop_1 = loop_1.lineTo(0.40508, -0.42329)
loop_1 = loop_1.lineTo(0.40641, -0.41053)
loop_1 = loop_1.lineTo(0.41265, -0.39096)
loop_1 = loop_1.lineTo(0.42111, -0.37564)
loop_1 = loop_1.lineTo(0.44173, -0.35303)
loop_1 = loop_1.lineTo(0.45728, -0.34274)
loop_1 = loop_1.lineTo(0.47172, -0.33644)
loop_1 = loop_1.lineTo(0.48979, -0.3321)
loop_1 = loop_1.lineTo(0.5153, -0.33157)
loop_1 = loop_1.lineTo(0.53228, -0.33501)
loop_1 = loop_1.lineTo(0.55099, -0.3426)
loop_1 = loop_1.lineTo(0.57352, -0.3589)
loop_1 = loop_1.lineTo(0.58663, -0.37427)
loop_1 = loop_1.lineTo(0.59575, -0.39051)
loop_1 = loop_1.lineTo(0.60216, -0.4104)
loop_1 = loop_1.lineTo(0.6035, -0.42326)
loop_1 = loop_1.close()
sketch_1=sketch_1.add(loop_1)
solid_1 = sketch_1.extrude(0.4)
result = solid_1
# ===== Operation Script =====
plane_op_1 = cq.Plane(origin=(0.0, 0.1, 0.0), normal=(0.0, 1.0, 0.0), xDir=(1.0, 0.0, 0.0))
sketch_op_1 = cq.Workplane(plane_op_1)
loop_1 = sketch_op_1.moveTo(-0.75004, 1e-05)
loop_1 = loop_1.circle(0.11639)
sketch_op_1=sketch_op_1.add(loop_1)
solid_op_1 = sketch_op_1.extrude(0.333)
result_op = solid_op_1

# ===== Combine using cut =====
final_result = result.cut(result_op)
