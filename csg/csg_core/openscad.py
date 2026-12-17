"""OpenSCAD serialization for the supported CSG IR."""

import numpy as np
from scipy.interpolate import BSpline

from . import candidates as candidate_module


_SPLINE_FUNCTIONS = """\
function sketch_knot_span(knots, u, lo, hi) = hi - lo <= 1 ? lo :
    let(mid=floor((lo + hi)/2)) u < knots[mid]
        ? sketch_knot_span(knots, u, lo, mid) : sketch_knot_span(knots, u, mid, hi);
function sketch_de_boor(knots, u, span, degree, points, level=1) =
    level > degree ? points[0] : sketch_de_boor(knots, u, span, degree,
        [for (j=[0:degree-level])
            let(i=span-degree+level+j, width=knots[i+degree-level+1]-knots[i],
                a=width > 0 ? (u-knots[i])/width : 0)
            (1-a)*points[j]+a*points[j+1]], level+1);
function sketch_spline_point(knots, controls, degree, u) =
    let(span=sketch_knot_span(knots, u, degree, len(controls)))
    sketch_de_boor(knots, u, span, degree, [for (i=[span-degree:span]) controls[i]]);
"""


def _number(value):
    # Round-trip the fitted coordinates. Rounding a box's center and size
    # independently to nine digits can separate two exactly shared faces.
    return repr(float(value)).removesuffix(".0")


def _format_vector(values):
    return "[" + ", ".join(_number(value) for value in values) + "]"


def _format_matrix(values):
    return "[" + ", ".join(_format_vector(row) for row in values) + "]"


def _extrusion_frame(parameters):
    axis = np.asarray(parameters["axis"], dtype=float)
    origin = np.asarray(parameters["axis_point"], dtype=float)
    lo, hi = parameters["extent"]
    transform = np.eye(4)
    transform[:3, :2] = parameters["basis"]
    transform[:3, 2] = axis
    transform[:3, 3] = origin + lo * axis
    return transform, float(hi - lo)


def _analytic_profile(segments, padding):
    from .edge_features import closed_profile_segments, profile_arc_parameters

    segments = closed_profile_segments(segments)
    terms = []
    for segment in segments:
        first = _format_vector(segment[0])
        terms.append(f"[{first}]")
        if len(segment) == 3:
            center, radius, start, sweep = profile_arc_parameters(segment)
            start, sweep = map(_number, np.rad2deg([start, sweep]))
            terms.append(
                f"let(c={_format_vector(center)}, r={_number(radius)}, start={start}, sweep={sweep}, "
                f"steps=max(2, ceil(abs(sweep)*max(128, $fn)/360 - 1e-10))) "
                f"[for (i=[1:steps-1]) let(a=start + sweep*i/steps) c + r*[cos(a), sin(a)]]"
            )
    lines = ",\n".join(f"{padding}  {term}" for term in terms)
    return f"concat(\n{lines}\n{padding})"


def _spline_sketch(parameters, profile):
    """Emit control geometry only when it reproduces the registered sampling."""
    keys = ("spline_degree", "spline_knots", "spline_control_points")
    if len(profile) < 2 or not all(key in parameters for key in keys):
        return None
    degree, knots, controls = (parameters[key] for key in keys)
    try:
        spline = BSpline(knots, controls, degree)
    except (TypeError, ValueError):
        return None
    samples = parameters.get("spline_sample_parameters")
    if samples is None:
        if "spline_straight_span_start" in parameters:
            return None
        samples = np.linspace(knots[degree], knots[len(controls)], len(profile),
                              endpoint=not parameters.get("spline_periodic", False))
    samples = np.asarray(samples, dtype=float)
    if samples.shape != (len(profile),) or not np.all(np.isfinite(samples)):
        return None
    if samples.min() < knots[degree] or samples.max() > knots[len(controls)]:
        return None
    tolerance = 1e-9 * max(np.linalg.norm(np.ptp(profile, axis=0)), 1e-9)
    evaluated = spline(samples)
    if np.max(np.linalg.norm(evaluated - profile, axis=1)) > tolerance:
        if np.max(np.linalg.norm(evaluated[::-1] - profile, axis=1)) > tolerance:
            return None
        samples = samples[::-1]
    if np.allclose(samples, np.linspace(samples[0], samples[-1], len(samples)), rtol=0, atol=1e-13):
        sample_source = (f"[for (i=[0:{len(samples)-1}]) {_number(samples[0])} "
                         f"+ i*{_number(samples[-1]-samples[0])}/{len(samples)-1}]")
    else:
        sample_source = _format_vector(samples)
    return (f"let(knots={_format_vector(knots)}, controls={_format_matrix(controls)}, degree={degree}, "
            f"samples={sample_source}) [for (u=samples) sketch_spline_point(knots, controls, degree, u)]")


def _rectangle_sketch(profile):
    if len(profile) != 4:
        return None
    u, v = profile[1] - profile[0], profile[3] - profile[0]
    width, height = np.linalg.norm(u), np.linalg.norm(v)
    if min(width, height) <= 0 or abs(u @ v) > 1e-8 * width * height:
        return None
    if np.linalg.norm(profile[0] + u + v - profile[2]) > 1e-8 * max(width, height):
        return None
    angle = np.rad2deg(np.arctan2(u[1], u[0]))
    return (f"translate({_format_vector(profile.mean(axis=0))}) rotate({_number(angle)}) "
            f"square({_format_vector([width, height])}, center=true);")


def _rounded_extrusion(parameters, padding):
    transform, height = _extrusion_frame(parameters)
    # The inward offset prism of a two-disk hull plus a ball is the hull
    # of its two rounded end cylinders. Revolve each meridian to avoid a
    # mesh literal or a costly 3D Minkowski sum at render time.
    children = []
    for center, radius in zip(parameters["profile_centers"], parameters["profile_radii"]):
        children.append(
            f"{padding}  translate({_format_vector([*center, 0])}) let(r={_number(radius)})\n"
            f"{padding}    rotate_extrude(convexity=10) polygon(points=concat(\n"
            f"{padding}      [[0, 0]],\n"
            f"{padding}      [for (i=[0:n]) let(a=90*i/n) [r-f+f*sin(a), f*(1-cos(a))]],\n"
            f"{padding}      [for (i=[n:-1:0]) let(a=90*i/n) [r-f+f*sin(a), h-f*(1-cos(a))]],\n"
            f"{padding}      [[0, h]]));"
        )
    return (
        f"{padding}multmatrix({_format_matrix(transform)})\n"
        f"{padding}let(h={_number(height)}, f={_number(parameters['rim_radius'])}, n=max(16, ceil($fn/4))) hull() {{\n"
        + "\n".join(children) + f"\n{padding}}}"
    )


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
    if "revolved_cutter" in node or op == "REVOLVED_PROFILE":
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
    if "revolved_cutter" in node or operation == "REVOLVED_PROFILE":
        profile = node["parameters"] if operation == "REVOLVED_PROFILE" else node["revolved_cutter"]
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
    if operation == "RIM_FILLET_EXTRUSION":
        return _rounded_extrusion(parameters, padding)
    if operation in {"EXTRUSION", "SPLINE_EXTRUSION", "DRAFTED_EXTRUSION"}:
        from .edge_features import circular_sketch

        transform, height = _extrusion_frame(parameters)
        scale_option = ""
        if operation == "DRAFTED_EXTRUSION":
            offset = np.asarray(parameters["top_offset"], dtype=float)
            transform[:3, 2] += (transform[:3, :2] @ offset) / height
            scale_option = f", scale={_number(parameters['top_scale'])}, slices=1"
        # A verified SCAD sketch may simplify the evaluated preview while the
        # stored solid profile remains authoritative for STEP/OBJ and scoring.
        sketch = parameters.get("scad_profile", parameters)
        profile = np.asarray(sketch.get("polygon", parameters.get("control_points_2d")), dtype=float)
        if operation == "EXTRUSION":
            circle = circular_sketch(profile)
            if circle is not None:
                center, radius = circle
                return (f"{padding}multmatrix({_format_matrix(transform)}) "
                        f"translate({_format_vector([*center, 0])}) "
                        f"cylinder(h={_number(height)}, r={_number(radius)}, $fn=max(128, $fn));")
        extrude = (f"{padding}multmatrix({_format_matrix(transform)}) "
                   f"linear_extrude(height={_number(height)}{scale_option}, convexity=10)")
        if "profile_segments" in sketch:
            polygon = _analytic_profile(sketch["profile_segments"], padding + "  ")
        elif operation == "SPLINE_EXTRUSION":
            polygon = _spline_sketch(parameters, profile) or _format_matrix(profile)
        else:
            rectangle = _rectangle_sketch(profile)
            if rectangle is not None:
                return f"{extrude} {rectangle}"
            polygon = _format_matrix(profile)
        return f"{extrude} polygon(points={polygon});"
    raise ValueError(f"unsupported CSG operation: {operation}")


def csg_to_openscad(node, indent=0, *, facets=64, preview_render=True, seam_overlap=0):
    """Serialize IR with bounded preview expansion and explicit tessellation.

    ``facets=0`` uses OpenSCAD's own $fa/$fs; ``preview_render=False`` emits
    the raw Boolean tree for consumers that do not use OpenCSG preview.
    Positive seam_overlap is a fraction of the model diagonal used to
    bridge touching planar caps. Zero preserves the original dimensions.
    """
    if not isinstance(facets, (int, np.integer)) or facets < 0 or (0 < facets < 3):
        raise ValueError("facets must be 0 or an integer >= 3")
    if seam_overlap:
        from .seams import overlap_planar_contacts
        node = overlap_planar_contacts(node, seam_overlap)
    source = _serialize(node, indent, preview_render)
    if "sketch_spline_point(" in source:
        source = _SPLINE_FUNCTIONS + "\n" + source
    return f"{' ' * indent}$fn = {facets};\n{source}" if facets else source


class OpenSCADExporter:
    """Serialize supported CSG IR nodes to OpenSCAD source."""

    @staticmethod
    def generate(csg_ir, indent=0, **options):
        return csg_to_openscad(csg_ir, indent=indent, **options)


__all__ = ["OpenSCADExporter", "csg_to_openscad"]
