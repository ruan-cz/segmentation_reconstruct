"""OpenSCAD serialization for the supported CSG IR."""

import numpy as np

from . import candidates as candidate_module


def _number(value):
    # Round-trip the fitted coordinates. Rounding a box's center and size
    # independently to nine digits can separate two exactly shared faces.
    return repr(float(value)).removesuffix(".0")


def _format_vector(values):
    return "[" + ", ".join(_number(value) for value in values) + "]"


def _format_matrix(values):
    return "[" + ", ".join(_format_vector(row) for row in values) + "]"


def _axis_rotation(axis):
    axis = candidate_module._normalize(axis)
    reference = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(reference, axis), -1.0, 1.0))
    angle = np.rad2deg(np.arccos(dot))
    rotation_axis = np.cross(reference, axis)
    if np.linalg.norm(rotation_axis) <= candidate_module.EPSILON:
        rotation_axis = np.array([1.0, 0.0, 0.0])
    return angle, candidate_module._normalize(rotation_axis)


def _clip_shape(shape, clip_bounds, padding):
    """Wrap a mother surface in an AABB intersection for partial features."""
    if clip_bounds is None:
        return shape
    clip_bounds = np.asarray(clip_bounds, dtype=float)
    if clip_bounds.shape != (2, 3) or not np.all(np.isfinite(clip_bounds)):
        return shape
    center = (clip_bounds[0] + clip_bounds[1]) / 2.0
    size = np.maximum(clip_bounds[1] - clip_bounds[0], 1e-9)
    return (
        f"{padding}intersection() {{\n"
        f"{shape}\n"
        f"{padding}  translate({_format_vector(center)}) "
        f"cube({_format_vector(size)}, center=true);\n"
        f"{padding}}}"
    )


def _preview_terms(node, negative=False):
    """Bounded estimate of complement distribution, including clip planes."""
    op = node["op"]
    if "revolved_cutter" in node:
        return 1
    if op not in {"UNION", "DIFFERENCE", "INTERSECTION"}:
        p = node.get("parameters", {})
        return 1 + (int(p.get("clip_bounds") is not None) + len(p.get("clip_planes", [])) if negative else 0)
    if op == "DIFFERENCE":
        counts = [_preview_terms(child, negative if index == 0 else not negative)
                  for index, child in enumerate(node["children"])]
        multiply = not negative
    else:
        counts = [_preview_terms(child, negative) for child in node["children"]]
        multiply = (op == "INTERSECTION") != negative
    total = 1 if multiply else 0
    for count in counts:
        total = min(9, total * count if multiply else total + count)
    return total


def _serialize(node, indent=0, preview_render=True):
    """Serialize the supported CSG IR recursively as OpenSCAD source."""
    padding = " " * indent
    operation = node["op"]
    if operation == "EMPTY":
        return f"{padding}// empty CSG"
    if "revolved_cutter" in node:
        profile = node["revolved_cutter"]
        angle, rotation_axis = _axis_rotation(profile["axis"])
        polygon = "[" + ", ".join(_format_vector(point) for point in profile["profile"]) + "]"
        return (
            f"{padding}translate({_format_vector(profile['axis_point'])}) "
            f"rotate(a={_number(angle)}, v={_format_vector(rotation_axis)}) "
            f"rotate_extrude(convexity=10) polygon(points={polygon});"
        )
    if operation in {"UNION", "DIFFERENCE", "INTERSECTION"}:
        name = {
            "UNION": "union",
            "DIFFERENCE": "difference",
            "INTERSECTION": "intersection",
        }[operation]
        children = []
        for index, child in enumerate(node["children"]):
            if (preview_render and operation == "DIFFERENCE" and index > 0
                    and _preview_terms(child, negative=True) > 8):
                # OpenCSG distributes complements of nested Boolean trees.
                # Evaluate a composite tool once rather than expanding it
                # against every additive term (100,000-item preview limit).
                source = _serialize(child, indent + 4, preview_render=False)
                children.append(f"{padding}  render(convexity=10) {{\n{source}\n{padding}  }}")
            else:
                children.append(_serialize(child, indent + 2, preview_render))
        body = "\n".join(children)
        return f"{padding}{name}() {{\n{body}\n{padding}}}"
    parameters = node["parameters"]
    if operation == "INNER_TORUS":
        # The concave round is the material inside a short cylinder after
        # removing the torus tube that defines its visible surface.
        cylinder = {
            "op": "CYLINDER",
            "parameters": {
                "axis_point": parameters["center"],
                "axis": parameters["axis"],
                "extent": parameters["extent"],
                "radius": parameters["major_radius"],
            },
        }
        torus = {
            "op": "TORUS",
            "parameters": {
                "center": parameters["center"],
                "axis": parameters["axis"],
                "major_radius": parameters["major_radius"],
                "minor_radius": parameters["minor_radius"],
            },
        }
        return _serialize(
            {"op": "DIFFERENCE", "children": [cylinder, torus]}, indent, preview_render
        )
    if operation == "CUBE":
        center = _format_vector(parameters["center"])
        angles = _format_vector(parameters["euler_xyz_degrees"])
        size = _format_vector(parameters["size"])
        base_padding = padding + "  " if parameters.get("clip_bounds") is not None else padding
        base = f"{base_padding}translate({center}) rotate({angles}) cube({size}, center=true);"
        base = _clip_shape(base, parameters.get("clip_bounds"), padding)
        clip_planes = parameters.get("clip_planes", [])
        if not clip_planes:
            return base
        span = 4.0 * max(float(np.linalg.norm(parameters["size"])), 1e-6)
        constraints = []
        for clip in clip_planes:
            normal = np.asarray(clip["normal"], dtype=float)
            point = np.asarray(clip["point"], dtype=float)
            angle, rotation_axis = _axis_rotation(normal)
            center = point - 0.5 * span * normal
            constraints.append(
                f"{padding}  translate({_format_vector(center)}) "
                f"rotate(a={_number(angle)}, v={_format_vector(rotation_axis)}) "
                f"cube({_format_vector([2 * span, 2 * span, span])}, center=true);"
            )
        return f"{padding}intersection() {{\n{base}\n" + "\n".join(constraints) + f"\n{padding}}}"
    if operation == "SPHERE":
        center = _format_vector(parameters["center"])
        base_padding = padding + "  " if parameters.get("clip_bounds") is not None else padding
        base = f"{base_padding}translate({center}) sphere(r={_number(parameters['radius'])});"
        return _clip_shape(base, parameters.get("clip_bounds"), padding)
    if operation in {"CYLINDER", "CONE"}:
        axis = np.asarray(parameters["axis"])
        extent = np.asarray(parameters["extent"])
        origin = np.asarray(parameters.get("axis_point", parameters.get("apex")))
        start = origin + axis * extent[0]
        height = float(extent[1] - extent[0])
        angle, rotation_axis = _axis_rotation(axis)
        if operation == "CYLINDER":
            shape = (
                f"cylinder(h={_number(height)}, "
                f"r={_number(parameters['radius'])}, center=false);"
            )
        else:
            radius0 = float(max(0.0, extent[0]) * np.tan(parameters["angle"]))
            radius1 = float(max(0.0, extent[1]) * np.tan(parameters["angle"]))
            shape = f"cylinder(h={_number(height)}, r1={_number(radius0)}, r2={_number(radius1)}, center=false);"
        base_padding = padding + "  " if parameters.get("clip_bounds") is not None else padding
        base = (
            f"{base_padding}translate({_format_vector(start)}) "
            f"rotate(a={_number(angle)}, v={_format_vector(rotation_axis)}) {shape}"
        )
        return _clip_shape(base, parameters.get("clip_bounds"), padding)
    if operation == "TORUS":
        angle, rotation_axis = _axis_rotation(parameters["axis"])
        center = _format_vector(parameters["center"])
        major = float(parameters["major_radius"])
        minor = float(parameters["minor_radius"])
        base_padding = padding + "  " if parameters.get("clip_bounds") is not None else padding
        base = (
            f"{base_padding}translate({center}) "
            f"rotate(a={_number(angle)}, v={_format_vector(rotation_axis)}) "
            f"rotate_extrude(convexity=10) translate([{_number(major)}, 0, 0]) circle(r={_number(minor)});"
        )
        return _clip_shape(base, parameters.get("clip_bounds"), padding)
    if operation in {"EXTRUSION", "SPLINE_EXTRUSION", "DRAFTED_EXTRUSION"}:
        axis = np.asarray(parameters["axis"], dtype=float)
        origin = np.asarray(parameters["axis_point"], dtype=float)
        extent = np.asarray(parameters["extent"], dtype=float)
        basis = np.asarray(parameters["basis"], dtype=float)
        start = origin + extent[0] * axis
        transform = np.eye(4)
        transform[:3, :2] = basis
        transform[:3, 2] = axis
        transform[:3, 3] = start
        height = float(extent[1] - extent[0])
        scale_option = ""
        if operation == "DRAFTED_EXTRUSION":
            offset = np.asarray(parameters["top_offset"], dtype=float)
            transform[:3, 2] = axis + (basis @ offset) / height
            scale_option = f", scale={_number(parameters['top_scale'])}, slices=1"
        profile = parameters.get("polygon", parameters.get("control_points_2d"))
        polygon = "[" + ", ".join(
            _format_vector(point) for point in profile
        ) + "]"
        return (
            f"{padding}multmatrix({_format_matrix(transform)}) "
            f"linear_extrude(height={_number(height)}{scale_option}, convexity=10) polygon(points={polygon});"
        )
    raise ValueError(f"unsupported CSG operation: {operation}")


def csg_to_openscad(node, indent=0, *, facets=64, preview_render=True):
    """Serialize IR with bounded preview expansion and explicit tessellation.

    ``facets=0`` uses OpenSCAD's own $fa/$fs; ``preview_render=False`` emits
    the raw Boolean tree for consumers that do not use OpenCSG preview.
    """
    if not isinstance(facets, (int, np.integer)) or facets < 0 or (0 < facets < 3):
        raise ValueError("facets must be 0 or an integer >= 3")
    source = _serialize(node, indent, preview_render)
    return f"{' ' * indent}$fn = {facets};\n{source}" if facets else source


class OpenSCADExporter:
    """Serialize supported CSG IR nodes to OpenSCAD source."""

    @staticmethod
    def generate(csg_ir, indent=0, **options):
        return csg_to_openscad(csg_ir, indent=indent, **options)


__all__ = ["OpenSCADExporter", "csg_to_openscad"]
