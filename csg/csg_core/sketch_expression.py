"""Select compact extrusion sketches within a measured loss budget."""

import numpy as np

from .candidates import _polygon_boundary_distance, _simplify_polygon
from .edge_features import _profile_segments, circular_sketch, sample_profile
from .shared_patches import _section_occupancy
from .validation import _mesh_contains_grid, _node_bounds, _voxel_axes, csg_contains


def _simple_ring(points):
    """Check that nonadjacent edges of the closed tessellated sketch do not meet."""
    ends = np.roll(points, -1, axis=0)
    edges = ends - points
    if np.any(np.linalg.norm(edges, axis=1) == 0):
        return False
    i, j = np.triu_indices(len(points), k=2)
    keep = (i != 0) | (j != len(points) - 1)
    i, j = i[keep], j[keep]
    low, high = np.minimum(points, ends), np.maximum(points, ends)
    overlap = np.all(np.maximum(low[i], low[j]) <= np.minimum(high[i], high[j]), axis=1)
    i, j = i[overlap], j[overlap]
    normal = np.column_stack((-edges[:, 1], edges[:, 0]))
    first = np.sum((points[j] - points[i]) * normal[i], axis=1) * np.sum((ends[j] - points[i]) * normal[i], axis=1)
    second = np.sum((points[i] - points[j]) * normal[j], axis=1) * np.sum((ends[i] - points[j]) * normal[j], axis=1)
    return not np.any((first <= 0) & (second <= 0))


def _compact_sketch(node, scale):
    if "children" in node:
        children = [_compact_sketch(child, scale) for child in node["children"]]
        count = sum(edited for _, edited in children)
        if count:
            return {**node, "children": [child for child, _ in children]}, count
        return node, 0
    if node["op"] != "EXTRUSION":
        return node, 0

    p = node["parameters"]
    original = np.asarray(p.get("polygon", []), dtype=float)
    if (original.ndim != 2 or original.shape[1] != 2 or len(original) < 12
            or not np.all(np.isfinite(original)) or p.get("clip_bounds") is not None
            or p.get("clip_planes")):
        return node, 0
    circle = circular_sketch(original)
    if circle is not None:
        center, radius = circle
        axis_point = np.asarray(p["axis_point"]) + np.asarray(p["basis"]) @ center
        return {**node, "op": "CYLINDER", "parameters": {
            "axis_point": axis_point.tolist(), "axis": p["axis"],
            "extent": p["extent"], "radius": radius,
        }}, 1
    if "profile_segments" in p:
        return node, 0

    tolerance = 8e-5 * scale
    distinct = np.linalg.norm(original - np.roll(original, 1, axis=0), axis=1) > 1e-10 * scale
    reduced = _simplify_polygon(original[distinct], tolerance)
    if len(reduced) < 3:
        return node, 0
    segments = _profile_segments(reduced, tolerance)
    has_arcs = any(len(segment) == 3 for segment in segments)
    # Compare mathematical pieces rather than the tessellation density.
    if len(segments) > len(original) / 2:
        return node, 0
    polygon = sample_profile(segments, count=128) if has_arcs else reduced
    if not _simple_ring(polygon):
        return node, 0
    if max(_polygon_boundary_distance(original, polygon).max(),
           _polygon_boundary_distance(polygon, original).max()) > 3 * tolerance:
        return node, 0
    parameters = {key: val for key, val in p.items() if key != "scad_profile"}
    parameters["polygon"] = polygon.tolist()
    if has_arcs:
        parameters["profile_segments"] = [segment.tolist() for segment in segments]
    return {**node, "parameters": parameters}, 1


def _iou(first, second):
    return float(np.count_nonzero(first & second) / max(1, np.count_nonzero(first | second)))


def select_sketch_expression(node, reference_mesh, *, mode="quality", max_iou_loss=0.003):
    """Select the quality IR or a compact IR checked against it and the source.

    Loss is an absolute IoU difference on each common 48/96 grid. The
    compact shape must also agree with the quality shape within that budget.
    """
    if mode not in {"quality", "compact"}:
        raise ValueError("sketch expression must be 'quality' or 'compact'")
    if mode == "quality":
        return node, {"mode": mode, "status": "quality", "simplified_profiles": 0}
    if not np.isfinite(max_iou_loss) or not 0 <= max_iou_loss < 1:
        raise ValueError("max_iou_loss must be in [0, 1)")
    report = {"mode": mode, "max_iou_loss": float(max_iou_loss), "simplified_profiles": 0}
    if reference_mesh is None or not reference_mesh.is_volume:
        return node, {**report, "status": "reference_not_closed"}
    scale = float(np.linalg.norm(reference_mesh.extents))
    compact, count = _compact_sketch(node, scale)
    if count == 0:
        return node, {**report, "status": "no_compact_sketch"}

    boxes = np.stack((reference_mesh.bounds, _node_bounds(node), _node_bounds(compact)))
    bounds = np.stack((boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)))
    report["scores"] = scores = {}
    for resolution in (48, 96):
        axes, pitch = _voxel_axes(bounds, resolution)
        try:
            target = _mesh_contains_grid(reference_mesh, axes, pitch)
        except (ImportError, OSError):
            target = _section_occupancy(reference_mesh, axes, pitch)
        if target is None or not target.any():
            continue
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        original = csg_contains(node, grid)
        proposed = csg_contains(compact, grid)
        scores[resolution] = {"quality_iou": _iou(original, target),
                              "compact_iou": _iou(proposed, target),
                              "compact_vs_quality_iou": _iou(proposed, original)}
    if len(scores) != 2:
        return node, {**report, "status": "reference_unscoreable"}
    if any(s["quality_iou"] - s["compact_iou"] > max_iou_loss + 1e-12
           or 1.0 - s["compact_vs_quality_iou"] > max_iou_loss + 1e-12 for s in scores.values()):
        return node, {**report, "status": "outside_loss_budget"}
    return compact, {**report, "status": "compact", "simplified_profiles": count}
