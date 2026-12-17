"""Evaluate CSG IR as Open CASCADE solids and export a STEP B-rep.

OCP is optional and loaded only when STEP functionality is requested.  The
STEP file contains the evaluated boundary, not the original CSG expression.
"""

from functools import lru_cache
from importlib import import_module
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np


@lru_cache(maxsize=1)
def _ocp():
    modules = {
        "gp": "gp_Pnt gp_Dir gp_Vec gp_Ax2 gp_Pln gp_Trsf",
        "BRep": "BRep_Builder",
        "TopoDS": "TopoDS_Compound TopoDS",
        "TopAbs": "TopAbs_SOLID TopAbs_IN TopAbs_ON",
        "TopExp": "TopExp_Explorer",
        "TopTools": "TopTools_ListOfShape",
        "BRepClass3d": "BRepClass3d_SolidClassifier",
        "BRepBndLib": "BRepBndLib",
        "Bnd": "Bnd_Box",
        "BRepGProp": "BRepGProp",
        "GProp": "GProp_GProps",
        "BRepMesh": "BRepMesh_IncrementalMesh",
        "BRepPrimAPI": (
            "BRepPrimAPI_MakeBox BRepPrimAPI_MakeCylinder BRepPrimAPI_MakeCone "
            "BRepPrimAPI_MakeSphere BRepPrimAPI_MakeTorus BRepPrimAPI_MakePrism "
            "BRepPrimAPI_MakeHalfSpace"
        ),
        "BRepBuilderAPI": (
            "BRepBuilderAPI_Transform BRepBuilderAPI_MakePolygon "
            "BRepBuilderAPI_MakeFace BRepBuilderAPI_MakeEdge BRepBuilderAPI_MakeWire "
            "BRepBuilderAPI_NurbsConvert"
        ),
        "BRepAlgoAPI": "BRepAlgoAPI_Fuse BRepAlgoAPI_Cut BRepAlgoAPI_Common",
        "BRepCheck": "BRepCheck_Analyzer",
        "Precision": "Precision",
        "Geom": "Geom_BSplineCurve",
        "TColgp": "TColgp_Array1OfPnt",
        "TColStd": "TColStd_Array1OfReal TColStd_Array1OfInteger",
        "STEPControl": "STEPControl_Writer STEPControl_Reader STEPControl_AsIs",
        "IFSelect": "IFSelect_RetDone",
    }
    try:
        api = {}
        for module_name, names in modules.items():
            module = import_module(f"OCP.{module_name}")
            api.update({name: getattr(module, name) for name in names.split()})
    except ImportError as error:
        raise ImportError(
            "STEP and OBJ export require Open CASCADE: install the optional dependency "
            "with `python -m pip install -r csg/requirements-step.txt` in the "
            "notebook's Python environment. OpenSCAD export does not require it."
        ) from error
    return SimpleNamespace(**api)


def _vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return values


def _unit(values):
    axis = _vector(values, "axis/normal")
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        raise ValueError("axis/normal must be nonzero")
    return axis / length


def _empty(api):
    shape = api.TopoDS_Compound()
    api.BRep_Builder().MakeCompound(shape)
    return shape


def _solids(api, shape):
    explorer = api.TopExp_Explorer(shape, api.TopAbs_SOLID)
    solids = []
    while explorer.More():
        solids.append(api.TopoDS.Solid_s(explorer.Current()))
        explorer.Next()
    return solids


def _regularize(api, shape):
    """Discard zero-volume faces/edges from a Boolean result."""
    solids = _solids(api, shape)
    if len(solids) == 1:
        return solids[0]
    compound = _empty(api)
    builder = api.BRep_Builder()
    for solid in solids:
        builder.Add(compound, solid)
    return compound


class _BooleanFailure(ValueError):
    pass


def _boolean(api, operation, left, right, tolerance):
    left_empty = not _solids(api, left)
    right_empty = not _solids(api, right)
    if left_empty or right_empty:
        if operation == "UNION":
            return right if left_empty else left
        if operation == "DIFFERENCE" and right_empty:
            return left
        return _empty(api)
    algorithm = {
        "UNION": api.BRepAlgoAPI_Fuse,
        "DIFFERENCE": api.BRepAlgoAPI_Cut,
        "INTERSECTION": api.BRepAlgoAPI_Common,
    }[operation]()
    arguments = api.TopTools_ListOfShape()
    arguments.Append(left)
    tools = api.TopTools_ListOfShape()
    tools.Append(right)
    algorithm.SetArguments(arguments)
    algorithm.SetTools(tools)
    algorithm.SetNonDestructive(True)
    algorithm.SetFuzzyValue(tolerance)
    algorithm.Build()
    if not algorithm.IsDone() or algorithm.Shape().IsNull():
        raise _BooleanFailure(f"Open CASCADE failed to evaluate {operation}")
    return _regularize(api, algorithm.Shape())


def _transform(api, shape, rotation, translation):
    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("rotation must be a finite 3 x 3 matrix")
    transform = api.gp_Trsf()
    matrix = np.column_stack((rotation, translation))
    transform.SetValues(*matrix.reshape(-1).tolist())
    return api.BRepBuilderAPI_Transform(shape, transform, True).Shape()


def _axis_frame(api, point, axis, seam_angle):
    """Choose a periodic seam without changing an axisymmetric solid."""
    direction = api.gp_Dir(*axis)
    origin = api.gp_Pnt(*point)
    if seam_angle is None:
        return api.gp_Ax2(origin, direction)
    reference = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    perpendicular = reference - np.dot(reference, axis) * axis
    perpendicular /= np.linalg.norm(perpendicular)
    perpendicular = (
        np.cos(seam_angle) * perpendicular
        + np.sin(seam_angle) * np.cross(axis, perpendicular)
    )
    return api.gp_Ax2(origin, direction, api.gp_Dir(*perpendicular))


def _bspline_wire(api, parameters, origin, axis, basis, start):
    """Translate a spline profile to a bounded OCCT wire.

    The nonperiodic OCCT representation uses the full extended knot/control
    arrays. Its active interval [knots[degree], knots[-degree-1]] is exactly
    the original periodic profile interval; no refitting or tessellation.
    """
    degree = int(parameters["spline_degree"])
    controls = np.asarray(parameters["spline_control_points"], dtype=float)
    knots = np.asarray(parameters["spline_knots"], dtype=float)
    if controls.ndim != 2 or controls.shape[1] != 2:
        raise ValueError("spline_control_points must have shape (n, 2)")
    if len(knots) != len(controls) + degree + 1 or np.any(np.diff(knots) < 0):
        raise ValueError("inconsistent B-spline knots, controls or degree")
    poles = api.TColgp_Array1OfPnt(1, len(controls))
    world = origin + controls @ basis.T + start * axis
    for index, point in enumerate(world, 1):
        poles.SetValue(index, api.gp_Pnt(*point))
    unique, counts = np.unique(knots, return_counts=True)
    knot_array = api.TColStd_Array1OfReal(1, len(unique))
    multiplicities = api.TColStd_Array1OfInteger(1, len(unique))
    for index, (knot, count) in enumerate(zip(unique, counts), 1):
        knot_array.SetValue(index, float(knot))
        multiplicities.SetValue(index, int(count))
    curve = api.Geom_BSplineCurve(poles, knot_array, multiplicities, degree, False)
    first = float(knots[degree])
    last = float(knots[-degree-1])
    straight = parameters.get("spline_straight_span_start")
    if straight is not None and not first < straight < last:
        raise ValueError("spline straight span must start inside its active interval")
    curved_end = last if straight is None else float(straight)
    # Exact knot insertion/clamping keeps the active curve unchanged and
    # avoids inconsistent planar-cap integration on extended knot domains.
    curve.Segment(first, curved_end)
    edge = api.BRepBuilderAPI_MakeEdge(curve, first, curved_end)
    if not edge.IsDone():
        raise ValueError("could not construct a B-spline profile edge")
    wire = api.BRepBuilderAPI_MakeWire(edge.Edge())
    if straight is not None:
        # Preserve the supported side as an analytic plane when extruded.
        segment = api.BRepBuilderAPI_MakeEdge(curve.Value(curved_end), curve.Value(first))
        if not segment.IsDone():
            raise ValueError("could not construct the straight spline profile edge")
        wire.Add(segment.Edge())
    if not wire.IsDone():
        raise ValueError("could not construct a closed spline profile wire")
    return wire.Wire()


def _extrusion(api, operation, parameters, spline_mode):
    axis = _unit(parameters["axis"])
    origin = _vector(parameters["axis_point"], "axis_point")
    basis = np.asarray(parameters["basis"], dtype=float)
    extent = np.asarray(parameters["extent"], dtype=float)
    if basis.shape != (3, 2) or extent.shape != (2,) or extent[1] <= extent[0]:
        raise ValueError("extrusion requires a 3 x 2 basis and increasing extent")
    if operation == "RIM_FILLET_EXTRUSION" or "profile_segments" in parameters:
        from OCP.GC import GC_MakeArcOfCircle
        from .edge_features import closed_profile_segments, rim_profile

        profile = (rim_profile(parameters) if operation == "RIM_FILLET_EXTRUSION"
                   else closed_profile_segments(parameters["profile_segments"]))
        builder = api.BRepBuilderAPI_MakeWire()
        for segment in profile:
            geom = origin + np.asarray(segment) @ basis.T + extent[0] * axis
            points = [api.gp_Pnt(*point) for point in geom]
            curve = points if len(points) == 2 else [GC_MakeArcOfCircle(*points).Value()]
            edge = api.BRepBuilderAPI_MakeEdge(*curve)
            if not edge.IsDone():
                raise _BooleanFailure("could not build a line or arc in the extrusion profile")
            builder.Add(edge.Edge())
        if not builder.IsDone():
            raise _BooleanFailure("could not build the analytic extrusion profile wire")
        wire = builder.Wire()
    elif operation == "SPLINE_EXTRUSION" and spline_mode == "bspline":
        wire = _bspline_wire(api, parameters, origin, axis, basis, extent[0])
    else:
        profile = np.asarray(
            parameters.get("polygon", parameters.get("control_points_2d")), dtype=float
        )
        if profile.ndim != 2 or profile.shape[1] != 2 or len(profile) < 3:
            raise ValueError("extrusion requires a polygon with at least three points")
        polygon = api.BRepBuilderAPI_MakePolygon()
        for point in origin + profile @ basis.T + extent[0] * axis:
            polygon.Add(api.gp_Pnt(*point))
        polygon.Close()
        if not polygon.IsDone():
            raise ValueError("could not construct an extrusion profile wire")
        wire = polygon.Wire()
    face = api.BRepBuilderAPI_MakeFace(wire, True)
    if not face.IsDone():
        raise ValueError("could not construct a planar extrusion cap")
    prism = api.BRepPrimAPI_MakePrism(
        face.Face(), api.gp_Vec(*(axis * (extent[1] - extent[0]))), True
    )
    if not prism.IsDone():
        raise ValueError("could not construct an extrusion solid")
    shape = prism.Shape()
    if operation == "RIM_FILLET_EXTRUSION":
        from OCP.BRep import BRep_Tool
        from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedMapOfShape

        edges = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_EDGE, edges)
        fillet = BRepFilletAPI_MakeFillet(shape)
        for index in range(1, edges.Extent() + 1):
            edge = api.TopoDS.Edge_s(edges.FindKey(index))
            ends = [TopExp.FirstVertex_s(edge), TopExp.LastVertex_s(edge)]
            positions = np.array([BRep_Tool.Pnt_s(end).Coord() for end in ends])
            heights = (positions - origin) @ axis
            if np.any(np.all(np.abs(heights - extent[:, None]) <= api.Precision.Confusion_s(), axis=1)):
                fillet.Add(float(parameters["rim_radius"]), edge)
        fillet.Build()
        if not fillet.IsDone():
            raise ValueError("could not construct the two rim fillets")
        return fillet.Shape()
    return shape


def _build_brep(node, *, spline_mode, tolerance, seam_angle):
    """Evaluate the same IR with one choice of periodic surface seams."""
    if spline_mode not in {"bspline", "polygon"}:
        raise ValueError("spline_mode must be 'bspline' or 'polygon'")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    api = _ocp()

    def build(current):
        operation = current["op"]
        if operation == "EMPTY":
            return _empty(api)
        if operation in {"UNION", "DIFFERENCE", "INTERSECTION"}:
            children = current.get("children", [])
            if not children:
                if operation == "UNION":
                    return _empty(api)
                raise ValueError(f"{operation} requires at least one child")
            shape = build(children[0])
            for child in children[1:]:
                shape = _boolean(api, operation, shape, build(child), tolerance)
            return shape
        p = current["parameters"]
        if operation == "DRAFTED_EXTRUSION":
            from .candidates import _drafted_extrusion_planes, _drafted_extrusion_rings

            vertices = np.vstack(_drafted_extrusion_rings(p))
            lower, upper = vertices.min(axis=0), vertices.max(axis=0)
            margin = max(10.0 * tolerance, 1e-6 * np.linalg.norm(upper - lower))
            normals, origins = _drafted_extrusion_planes(p)
            return build({"op": "CUBE", "parameters": {
                "center": (lower + upper) / 2.0, "size": upper - lower + 2.0 * margin,
                "rotation": np.eye(3),
                "clip_planes": [{"normal": normal, "point": point}
                                for normal, point in zip(normals, origins)],
            }})
        if operation == "CUBE":
            size = _vector(p["size"], "size")
            if np.any(size <= 0):
                raise ValueError("cube size must be positive")
            shape = api.BRepPrimAPI_MakeBox(api.gp_Pnt(*(-size / 2)), *size).Shape()
            rotation = p.get("rotation")
            if rotation is None:
                from scipy.spatial.transform import Rotation

                rotation = Rotation.from_euler(
                    "xyz", p["euler_xyz_degrees"], degrees=True
                ).as_matrix()
            shape = _transform(api, shape, rotation, _vector(p["center"], "center"))
        elif operation == "SPHERE":
            shape = api.BRepPrimAPI_MakeSphere(
                api.gp_Pnt(*_vector(p["center"], "center")), float(p["radius"])
            ).Shape()
        elif operation in {"CYLINDER", "CONE"}:
            axis = _unit(p["axis"])
            extent = np.asarray(p["extent"], dtype=float)
            origin = _vector(p.get("axis_point", p.get("apex")), "axis_point/apex")
            frame = _axis_frame(api, origin + extent[0] * axis, axis, seam_angle)
            height = float(extent[1] - extent[0])
            if height <= 0:
                raise ValueError("cylinder/cone extent must be increasing")
            if operation == "CYLINDER":
                shape = api.BRepPrimAPI_MakeCylinder(frame, float(p["radius"]), height).Shape()
            else:
                radii = np.maximum(0, extent) * np.tan(p["angle"])
                # OCCT rejects positive apex radii below its construction
                # resolution. Treat only those sub-resolution radii as zero.
                radii[radii < api.Precision.Confusion_s()] = 0.0
                if not np.any(radii):
                    return _empty(api)
                shape = api.BRepPrimAPI_MakeCone(frame, *radii, height).Shape()
        elif operation == "TORUS":
            frame = _axis_frame(api, _vector(p["center"], "center"), _unit(p["axis"]), seam_angle)
            shape = api.BRepPrimAPI_MakeTorus(
                frame, float(p["major_radius"]), float(p["minor_radius"])
            ).Shape()
        elif operation == "INNER_TORUS":
            cylinder = {"op": "CYLINDER", "parameters": {
                "axis_point": p["center"], "axis": p["axis"],
                "extent": p["extent"], "radius": p["major_radius"],
            }}
            torus = {"op": "TORUS", "parameters": p}
            shape = _boolean(api, "DIFFERENCE", build(cylinder), build(torus), tolerance)
        elif operation == "REVOLVED_PROFILE":
            from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
            from OCP.gp import gp_Ax1

            axis = _unit(p["axis"])
            origin = _vector(p["axis_point"], "axis_point")
            direction = np.asarray(_axis_frame(api, origin, axis, seam_angle).XDirection().Coord())
            profile = api.BRepBuilderAPI_MakePolygon()
            for radius, height in p["profile"]:
                profile.Add(api.gp_Pnt(*(origin + radius * direction + height * axis)))
            profile.Close()
            face = api.BRepBuilderAPI_MakeFace(profile.Wire(), True)
            if not face.IsDone():
                raise ValueError("could not construct the revolved profile face")
            revolved = BRepPrimAPI_MakeRevol(face.Face(), gp_Ax1(api.gp_Pnt(*origin), api.gp_Dir(*axis)), True)
            if not revolved.IsDone():
                raise ValueError("could not revolve the profile")
            shape = revolved.Shape()
        elif operation in {"EXTRUSION", "SPLINE_EXTRUSION", "RIM_FILLET_EXTRUSION"}:
            shape = _extrusion(api, operation, p, spline_mode)
        else:
            raise ValueError(f"unsupported CSG operation: {operation}")
        bounds = p.get("clip_bounds")
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
                raise ValueError("clip_bounds must be a finite 2 x 3 array")
            size = bounds[1] - bounds[0]
            if np.any(size <= 0):
                return _empty(api)
            clip = api.BRepPrimAPI_MakeBox(api.gp_Pnt(*bounds[0]), *size).Shape()
            shape = _boolean(api, "INTERSECTION", shape, clip, tolerance)
        if operation == "CUBE":
            for clip in p.get("clip_planes", []):
                normal = _unit(clip["normal"])
                point = _vector(clip["point"], "clip plane point")
                face = api.BRepBuilderAPI_MakeFace(
                    api.gp_Pln(api.gp_Pnt(*point), api.gp_Dir(*normal))
                ).Face()
                halfspace = api.BRepPrimAPI_MakeHalfSpace(
                    face, api.gp_Pnt(*(point - normal))
                ).Solid()
                # A halfspace has a solid but is intentionally unbounded.
                shape = _boolean(api, "INTERSECTION", shape, halfspace, tolerance)
        return shape

    return build(node)


def _validation_samples(node):
    from .validation import _node_bounds, csg_contains

    def check(current):
        if current["op"] not in {"EMPTY", "UNION", "DIFFERENCE", "INTERSECTION", "CUBE",
                                 "SPHERE", "CYLINDER", "CONE", "TORUS", "INNER_TORUS",
                                 "EXTRUSION", "SPLINE_EXTRUSION", "DRAFTED_EXTRUSION",
                                 "RIM_FILLET_EXTRUSION", "REVOLVED_PROFILE"}:
            raise ValueError(f"unsupported CSG operation: {current['op']}")
        if current["op"] == "CUBE" and "rotation" not in current["parameters"]:
            from scipy.spatial.transform import Rotation

            p = dict(current["parameters"])
            p["rotation"] = Rotation.from_euler("xyz", p["euler_xyz_degrees"], degrees=True).as_matrix()
            return dict(current, parameters=p)
        if "children" in current:
            return dict(current, children=[check(child) for child in current["children"]])
        return current

    node = check(node)
    bounds = _node_bounds(node)
    points = np.random.default_rng(42).uniform(bounds[0], bounds[1], (2048, 3))
    return points, csg_contains(node, points)


def _shape_contains(api, shape, points):
    inside = np.zeros(len(points), dtype=bool)
    for solid in _solids(api, shape):
        box = api.Bnd_Box()
        api.BRepBndLib.AddOptimal_s(solid, box)
        bounds = np.asarray(box.Get()).reshape(2, 3)
        indices = np.flatnonzero(
            ~inside & np.all((points >= bounds[0] - 1e-7) & (points <= bounds[1] + 1e-7), axis=1)
        )
        classifier = api.BRepClass3d_SolidClassifier(solid)
        for index in indices:
            classifier.Perform(api.gp_Pnt(*points[index]), 1e-7)
            inside[index] = classifier.State() in {api.TopAbs_IN, api.TopAbs_ON}
    return inside


def _shape_agreement(api, shape, samples):
    points, expected = samples
    actual = _shape_contains(api, shape, points)
    union = np.count_nonzero(actual | expected)
    return float(np.count_nonzero(actual & expected) / union) if union else 1.0


def _shape_volume(api, shape):
    properties = api.GProp_GProps()
    error = api.BRepGProp.VolumePropertiesGK_s(shape, properties, 1e-9, False, True)
    if error < 0:
        raise ValueError("CAD volume integration failed")
    return float(properties.Mass())


def _compare_volumes(api, before, after, tolerance):
    first, second = _shape_volume(api, before), _shape_volume(api, after)
    if min(first, second) <= 0:
        raise ValueError("STEP solid must have positive volume")
    details = {"volume_method": "gauss_kronrod", "volume_before": first, "volume_after": second,
               "raw_gk_volume_before": first, "raw_gk_volume_after": second}
    relative = abs(first - second) / max(abs(first), 1e-12)
    if relative < 1e-6:
        return details
    # Periodic/tangent trimmed faces can give inconsistent quadrature even
    # with tiny reported integration error. Cross-check a converging pair of
    # independent surface triangulations and a geometric tolerance budget.
    box = api.Bnd_Box()
    api.BRepBndLib.AddOptimal_s(before, box)
    bounds = np.asarray(box.Get()).reshape(2, 3)
    scale = max(float(np.linalg.norm(bounds[1] - bounds[0])), tolerance)
    areas = []
    for shape in (before, after):
        props = api.GProp_GProps()
        api.BRepGProp.SurfaceProperties_s(shape, props)
        areas.append(abs(float(props.Mass())))
    allowed = max(1e-6 * abs(first), 4 * tolerance * max(areas))
    differences = []
    for relative_deflection in (1e-5, 3e-6):
        volumes = []
        for shape in (before, after):
            api.BRepMesh_IncrementalMesh(shape, scale * relative_deflection, False, 0.05, True).Perform()
            props = api.GProp_GProps()
            api.BRepGProp.VolumeProperties_s(shape, props, False, False, True)
            volumes.append(float(props.Mass()))
        differences.append(abs(volumes[0] - volumes[1]))
    if (min(volumes) <= 0 or differences[-1] > allowed
            or abs(differences[0] - differences[1]) > allowed / 4):
        raise ValueError("STEP round trip changed volume beyond geometric tolerance; destination was not replaced")
    details.update(volume_method="converged_triangulation", volume_before=volumes[0],
                   volume_after=volumes[1], volume_absolute_budget=allowed,
                   triangulation_difference_by_level=differences,
                   triangulation_relative_deflections=[1e-5, 3e-6])
    return details


def _profile_variants(node):
    """Fallback to the shared SCAD samples if exact arc trimming is unstable."""
    yield node

    def profiles(current):
        parameters = current.get("parameters", {})
        if "profile_segments" in parameters:
            yield parameters
        for child in current.get("children", []):
            yield from profiles(child)

    def sample(current, unsupported):
        if "children" in current:
            return {**current, "children": [sample(child, unsupported) for child in current["children"]]}
        parameters = current.get("parameters", {})
        if id(parameters) not in unsupported:
            return current
        return {**current, "parameters": {key: value for key, value in parameters.items()
                                          if key != "profile_segments"}}

    analytic = sorted(profiles(node), key=lambda p: -len(p["profile_segments"]))
    if analytic:
        yield sample(node, {id(analytic[0])})
        if len(analytic) > 1:
            yield sample(node, {id(parameters) for parameters in analytic})


def _brep_candidates(node, *, spline_mode, tolerance, max_tolerance=None, samples=None):
    """Retry invalid topology with alternative seams and bounded profile representations.

    Keep the historical OCCT frame first. For nearly tangent fitted surfaces,
    the intersection with a periodic seam can produce unorientable faces.
    Rebuild using stable reference frames rotated by 60, 90 and 20 degrees.
    A bounded fuzzy-tolerance retry handles fitted near-coincident faces. Circular
    profiles can use their shared samples when analytic trimming fails. Every
    candidate must agree with IR occupancy before being yielded.
    """
    api = _ocp()
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    max_tolerance = tolerance * 10 if max_tolerance is None else max_tolerance
    if not np.isfinite(max_tolerance) or max_tolerance < tolerance:
        raise ValueError("max_tolerance must be finite and >= tolerance")
    samples = _validation_samples(node) if samples is None else samples
    variants = tuple(_profile_variants(node))
    found_valid = False
    last_error = None
    for boolean_tolerance in dict.fromkeys((tolerance, max_tolerance)):
        for seam_angle in (None, np.pi / 3, np.pi / 2, np.pi / 9):
            for variant in variants:
                try:
                    shape = _build_brep(
                        variant, spline_mode=spline_mode, tolerance=boolean_tolerance, seam_angle=seam_angle
                    )
                except _BooleanFailure as error:
                    last_error = error
                    continue
                if api.BRepCheck_Analyzer(shape).IsValid():
                    agreement = _shape_agreement(api, shape, samples)
                    if agreement < 0.995:
                        last_error = ValueError(f"B-rep/IR occupancy IoU={agreement:.6f} < 0.995")
                        continue
                    found_valid = True
                    yield shape, {"boolean_tolerance": boolean_tolerance,
                                  "seam_degrees": None if seam_angle is None else float(np.rad2deg(seam_angle)),
                                  "brep_ir_sample_iou": agreement}
    if not found_valid:
        raise ValueError(f"CSG evaluation produced no valid, geometry-consistent B-rep after retries: {last_error}")


def csg_to_brep(node, *, spline_mode="bspline", tolerance=1e-7, max_tolerance=None):
    """Build an OCCT shape; spline_mode='polygon' matches SCAD profiles.

    Coordinates are preserved. Invalid topology or occupancy is
    retried with alternative periodic seams on cylinders, cones and tori;
    radii, axes, extents and the IR remain unchanged. Fuzzy tolerance may
    retry up to max_tolerance (default 10*tolerance). EMPTY is a compound.
    """
    return next(_brep_candidates(node, spline_mode=spline_mode, tolerance=tolerance,
                                 max_tolerance=max_tolerance))[0]


def _validate_step_file(api, path, expected_solids):
    """Reject exchange failures even when the in-memory B-rep was valid."""
    reader = api.STEPControl_Reader()
    if reader.ReadFile(str(path)) != api.IFSelect_RetDone:
        raise ValueError("Open CASCADE failed to read back the STEP file")
    reader.SetSystemLengthUnit(1.0)
    if reader.TransferRoots() < 1:
        raise ValueError("STEP round trip produced no transferable root")
    shape = reader.OneShape()
    if shape.IsNull() or not api.BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("STEP round trip produced an invalid B-rep; destination was not replaced")
    if len(_solids(api, shape)) != expected_solids:
        raise ValueError("STEP round trip changed the number of solids; destination was not replaced")
    return shape


def _write_step_shape(api, shape, path, tolerance, *, samples=None, diagnostics=None):
    """Atomically write one candidate, retaining the destination on failure."""
    writer = api.STEPControl_Writer()
    writer.Model().SetLocalLengthUnit(1.0)
    writer.Model().SetWriteLengthUnit(1.0)
    writer.SetTolerance(tolerance)
    if writer.Transfer(shape, api.STEPControl_AsIs) != api.IFSelect_RetDone:
        raise ValueError("Open CASCADE failed to transfer the B-rep to STEP")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}-", suffix=".step", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        if writer.Write(str(temporary_path)) != api.IFSelect_RetDone:
            raise OSError(f"Open CASCADE failed to write STEP file: {path}")
        roundtrip = _validate_step_file(api, temporary_path, len(_solids(api, shape)))
        if samples is not None and _shape_agreement(api, roundtrip, samples) < 0.995:
            raise ValueError("STEP round trip changed IR occupancy; destination was not replaced")
        volume_details = _compare_volumes(api, shape, roundtrip, tolerance)
        if diagnostics is not None:
            diagnostics.update(volume_details)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def csg_to_step(node, path, *, spline_mode="bspline", tolerance=1e-7, max_tolerance=None, diagnostics=None):
    """Write an evaluated STEP B-rep and return its Path.

    Model coordinates are interpreted as millimetres; no rescaling is applied.
    Validate a temporary file by reading it back before replacing the target.
    Failed attempts retry periodic seams, bounded fuzzy tolerance and the shared
    samples of circular profiles against unchanged IR occupancy. An unsuccessful
    export preserves the target file.
    """
    api = _ocp()
    samples = _validation_samples(node)
    last_error = None
    for shape, details in _brep_candidates(node, spline_mode=spline_mode, tolerance=tolerance,
                                          max_tolerance=max_tolerance, samples=samples):
        if not _solids(api, shape):
            raise ValueError("cannot export an empty CSG result as a STEP solid")
        for use_nurbs in (False, True):
            try:
                candidate = api.BRepBuilderAPI_NurbsConvert(shape, True).Shape() if use_nurbs else shape
                if not api.BRepCheck_Analyzer(candidate).IsValid():
                    continue
                volume_details = {}
                output = _write_step_shape(api, candidate, path, details["boolean_tolerance"],
                                           samples=samples, diagnostics=volume_details)
                if diagnostics is not None:
                    diagnostics.update(details, **volume_details, nurbs_conversion=use_nurbs,
                                       brep_valid=True, brep_solids=len(_solids(api, candidate)),
                                       occupancy_sample_count=len(samples[0]))
                return output
            except ValueError as error:
                last_error = error
    raise last_error


class STEPExporter:
    """File-based STEP counterpart to OpenSCADExporter."""

    generate = staticmethod(csg_to_step)


__all__ = ["STEPExporter", "csg_to_brep", "csg_to_step"]
