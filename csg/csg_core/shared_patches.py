"""Recover component-local support from merged segmentation patches."""

from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from .prismatic import component_footprint_envelopes, component_section_hypotheses, component_support_axes
from .refinement import _mesh_probes, _score
from .validation import _mesh_contains_grid, _node_bounds, _voxel_axes, csg_contains


def _regions(face_count, pairs):
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(face_count, face_count)).tocsr()
    return connected_components(graph, directed=False, return_labels=True)[1]


def _group_faces(face_ids, region_ids):
    values = region_ids[face_ids]
    order = np.argsort(values, kind="stable")
    return np.split(face_ids[order], np.flatnonzero(np.diff(values[order])) + 1)


def split_component_patches(segmented_mesh):
    """Split disconnected supports and well-observed planar seams within one label.

    Leave a connected curved support intact. Every face retains exactly one
    owner so search coverage cannot count a shared support twice.
    """
    mesh = segmented_mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    colors = np.asarray(mesh.visual.face_colors)[:, :3]
    _, labels = np.unique(colors, axis=0, return_inverse=True)
    labels = labels.reshape(-1)
    changed = labels.copy()
    pairs = mesh.face_adjacency
    pairs = pairs[labels[pairs[:, 0]] == labels[pairs[:, 1]]]
    connectivity = _regions(len(labels), pairs)
    normals = mesh.face_normals
    coplanar = np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) >= 1.0 - 1e-6
    planes = _regions(len(labels), pairs[coplanar])
    tolerance = 2e-6 * np.linalg.norm(mesh.extents)
    split_count = 0
    next_label = int(labels.max()) + 1
    for label in np.unique(labels):
        face_ids = np.flatnonzero(labels == label)
        min_area = max(0.02 * mesh.area_faces[face_ids].sum(), 1e-5 * mesh.area)
        supported = []
        for component in _group_faces(face_ids, connectivity):
            if mesh.area_faces[component].sum() < min_area:
                continue
            flat = []
            for group in _group_faces(component, planes):
                if len(group) < 2 or mesh.area_faces[group].sum() < min_area:
                    continue
                dominant = group[np.argmax(mesh.area_faces[group])]
                points = mesh.vertices[np.unique(mesh.faces[group])]
                origin = mesh.vertices[mesh.faces[dominant, 0]]
                if np.max(np.abs((points - origin) @ normals[dominant])) <= tolerance:
                    flat.append(group)
            if len(flat) > 1:
                supported.extend(flat)
                residue = np.setdiff1d(component, np.concatenate(flat), assume_unique=True)
                if mesh.area_faces[residue].sum() >= min_area:
                    supported.append(residue)
            else:
                supported.append(component)
        if len(supported) < 2:
            continue
        supported.sort(key=lambda group: -mesh.area_faces[group].sum())
        for group in supported[1:]:
            changed[group] = next_label
            next_label += 1
        split_count += len(supported) - 1
    if split_count == 0:
        return segmented_mesh, 0
    mesh.visual.face_colors = np.column_stack((changed // 65536, changed // 256 % 256, changed % 256)).astype(np.uint8)
    return mesh, split_count


def _section_occupancy(mesh, axes, pitch):
    """Use exact section edges for parity when no spatial ray index is available."""
    inside = np.zeros(tuple(map(len, axes)), dtype=bool)
    for index, height in enumerate(axes[2]):
        section = mesh.section(plane_origin=(0, 0, height + pitch * 1e-8), plane_normal=(0, 0, 1))
        if section is None:
            continue
        if not section.is_closed:
            return None
        rings = section.discrete
        if not rings:
            return None
        starts = np.concatenate([ring[:-1, :2] for ring in rings])
        ends = np.concatenate([ring[1:, :2] for ring in rings])
        for row, y in enumerate(axes[1]):
            crosses = (starts[:, 1] > y) != (ends[:, 1] > y)
            a, b = starts[crosses], ends[crosses]
            crossings = np.sort(a[:, 0] + (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]))
            inside[:, row, index] = np.searchsorted(crossings, axes[0], side="right") % 2 == 1
    return inside.ravel()


def _section_probes(mesh, bounds, resolution, samples, seed):
    axes, pitch = _voxel_axes(bounds, resolution)
    occupied = _section_occupancy(mesh, axes, pitch)
    if occupied is None or np.count_nonzero(occupied) < 16:
        return None
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    surface, faces = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    # The fallback has no arbitrary-point ray queries. Keep the signed probes
    # local to their oriented triangles and confirm again on a finer grid.
    offset = 0.0002 * min(mesh.extents) * mesh.face_normals[faces]
    return grid, occupied, np.vstack((surface - offset, surface + offset))


def _replace_box_stock(node, silhouette, tolerance):
    """Turn a footprint-clipped box and its original cutters into a true prism."""
    if node["op"] != "DIFFERENCE" or node["children"][0]["op"] != "CUBE":
        return None
    stock, *cutters = node["children"]
    profile, *holes = silhouette["children"] if silhouette["op"] == "DIFFERENCE" else [silhouette]
    if profile["op"] != "EXTRUSION" or any(hole["op"] != "EXTRUSION" for hole in holes):
        return None
    box = stock["parameters"]
    if box.get("clip_bounds") is not None or box.get("clip_planes") or "rotation" not in box:
        return None
    p = profile["parameters"]
    axis = np.asarray(p["axis"])
    rotation = np.asarray(box["rotation"])
    parallel = int(np.argmax(np.abs(axis @ rotation)))
    if abs(axis @ rotation[:, parallel]) < 1 - 1e-10:
        return None
    sizes = np.asarray(box["size"])
    center = np.asarray(box["center"])
    origin = np.asarray(p["axis_point"])
    outline = np.asarray(p["polygon"]) @ np.asarray(p["basis"]).T + origin
    transverse = np.arange(3) != parallel
    if np.any(np.abs((outline - center) @ rotation[:, transverse]) > sizes[transverse] / 2 + tolerance):
        return None
    station = float((center - origin) @ axis)
    lower, upper = np.asarray([station - sizes[parallel] / 2, station + sizes[parallel] / 2])
    lo, hi = max(float(lower), p["extent"][0]), min(float(upper), p["extent"][1])
    if hi <= lo:
        return None

    if len(cutters) == 1 and cutters[0]["op"] == "UNION":
        cutters = list(cutters[0]["children"])
    for hole in holes:
        # Keep the silhouette's hole unless an existing cylindrical cutter
        # already crosses the entire replacement stock and covers the loop.
        hp = hole["parameters"]
        if not np.allclose(hp["axis"], axis, rtol=0.0, atol=1e-8):
            return None
        ring = np.asarray(hp["polygon"]) @ np.asarray(hp["basis"]).T + hp["axis_point"]
        ring_at_caps = ring[None, :, :] + np.asarray([lo, hi])[:, None, None] * axis
        for cutter in cutters:
            if cutter["op"] != "CYLINDER" or cutter["parameters"].get("clip_bounds") is not None:
                continue
            cp = cutter["parameters"]
            if abs(axis @ cp["axis"]) < 1 - 1e-10:
                continue
            local = ring_at_caps - cp["axis_point"]
            heights = local @ cp["axis"]
            radial = local - heights[..., None] * np.asarray(cp["axis"])
            if (heights.min() >= cp["extent"][0] - tolerance
                    and heights.max() <= cp["extent"][1] + tolerance
                    and np.linalg.norm(radial, axis=-1).max() <= cp["radius"] + tolerance):
                break
        else:
            cutters.append(hole)
    stock = {**profile, "parameters": {**p, "extent": [lo, hi]}}
    return {"op": "DIFFERENCE", "children": [stock, *cutters]}


def _profile_feature_candidates(node, mesh, method):
    from .edge_features import countersunk_hypotheses, fit_profile_arcs, rounded_rim_hypotheses

    axes = tuple(component_support_axes(mesh))
    for feature in rounded_rim_hypotheses(mesh, axes):
        yield "rim_fillet_extrusion", feature
    try:
        scale = float(np.linalg.norm(mesh.extents))
        if method == "component_footprint_clip":
            base, footprint = node["children"]
            node = fit_profile_arcs(node, scale)
            yield "analytic_footprint_clip", node
            profile = node["children"][1]
            prism = _replace_box_stock(base, profile, 2e-6 * scale)
            if prism is not None:
                yield "analytic_stock_extrusion", prism
        profiles = [fit_profile_arcs(profile, scale) for profile in component_footprint_envelopes(mesh)]
    except ImportError:
        return
    if len(profiles) < 2:
        return
    if method == "component_footprint_clip":
        yield "projected_profile_intersection", {"op": "INTERSECTION", "children": [node, *profiles]}
        return
    bores = list(countersunk_hypotheses(mesh, axes))
    # Prefer two independent silhouettes when the third adds no evidence.
    for count in range(2, len(profiles) + 1):
        for subset in combinations(profiles, count):
            envelope = {"op": "INTERSECTION", "children": list(subset)}
            if bores:
                yield "projected_profiles_with_countersinks", {"op": "DIFFERENCE", "children": [envelope, *bores]}
            yield "projected_profile_intersection", envelope


def _recessed_boss(node, mesh):
    """Recognize an annular shoulder misfit as a clipped spherical cutter."""
    if node["op"] != "DIFFERENCE" or len(node["children"]) != 2:
        return
    stock, tools = node["children"]
    if stock["op"] != "UNION" or tools["op"] != "UNION":
        return
    if sorted(c["op"] for c in stock["children"]) != ["CYLINDER", "SPHERE"]:
        return
    boss, ball = sorted(stock["children"], key=lambda c: c["op"])
    p = boss["parameters"]
    if p.get("clip_bounds") is not None:
        return
    axis = np.asarray(p["axis"], float)
    origin = np.asarray(p["axis_point"], float)
    lo, hi = p["extent"]
    center = np.asarray(ball["parameters"]["center"])
    if (origin - center) @ axis < 0:
        axis, lo, hi = -axis, -hi, -lo
    scale = np.linalg.norm(mesh.extents)
    offset = mesh.vertices - origin
    height = offset @ axis
    radius = np.linalg.norm(offset - height[:, None] * axis, axis=1)
    # Require evidence for the post top and two distinct concentric rims
    # at the foot. Do not infer a boss just from a pair of bounding boxes.
    tol = scale * 2e-5
    post = abs(radius - p["radius"]) < tol
    if min(np.sum(post & (abs(height - h) < tol)) for h in (lo, hi)) < 8:
        return
    outer = (abs(height - lo) < tol) & (radius > p["radius"] + tol)
    if outer.sum() < 8:
        return
    r = float(np.max(radius[outer]))
    wall = abs(radius - r) < tol
    if (wall & outer).sum() < 8 or (wall & (height > lo + tol)).sum() < 8:
        return
    for tool in tools["children"]:
        if tool["op"] != "SPHERE" or tool["parameters"].get("clip_bounds") is None:
            continue
        q = tool["parameters"]
        if abs(q["radius"] - r) > 0.03*r or np.linalg.norm(np.cross(axis, np.asarray(q["center"])-origin)) > tol:
            continue
        bore = {"op": "CYLINDER", "patch_ids": tool.get("patch_ids", []),
                "parameters": dict(axis=axis.tolist(), axis_point=origin.tolist(),
                                   extent=[lo, float(height.max() + scale*0.01)], radius=r)}
        cutters = [bore if c is tool else c for c in tools["children"]]
        body = {"op": "DIFFERENCE", "children": [ball, {"op": "UNION", "children": cutters}]}
        post = dict(boss, parameters=dict(p, axis=axis.tolist(), extent=[lo - tol, hi]))
        return {"op": "UNION", "children": [body, post]}


def refine_component_csg(original, segmented_mesh, target_mesh=None, *, min_patch_faces=1, include_torus=True):
    """Consider component-local hypotheses only when they improve the current run."""
    target = (segmented_mesh if target_mesh is None else target_mesh).copy()
    if not target.is_volume:
        target.merge_vertices(merge_tex=True, merge_norm=True)
    if not target.is_volume:
        return original, {"status": "reference_not_closed"}
    bounds = target.bounds + np.stack((-0.12 * target.extents, 0.12 * target.extents))
    section_backend = False
    try:
        probes = _mesh_probes(target, bounds, resolution=24, samples=384, seed=13,
                              relative_offset=0.003, adaptive=True)
    except (ImportError, OSError):
        section_backend = True
        probes = _section_probes(target, bounds, 24, 384, 13)
    if probes is None:
        return original, {"status": "insufficient_boundary_probes"}
    baseline = _score(original, probes)
    boss = _recessed_boss(original, target)
    if boss is not None:
        score = _score(boss, probes)
        if score[0] > baseline[0] and np.all(score >= baseline):
            return boss, {"status": "annular_recess_with_boss"}
    # Oblique fitted axes can leave hairline cracks between stacked,
    # box-trimmed cylinders. Extend both caps and their trimming boxes.
    stock = original["children"][0] if original["op"] == "DIFFERENCE" else original
    if stock["op"] == "UNION" and sum(
        child["op"] == "CYLINDER" and child["parameters"].get("clip_bounds") is not None
        for child in stock["children"]
    ) >= 2:
        from .seams import overlap_planar_contacts

        joined = overlap_planar_contacts(original, 2e-5)
        if joined is not original and np.all(_score(joined, probes) >= baseline):
            return joined, {"status": "overlapping_trimmed_caps"}
    if baseline[0] >= 0.985:
        return original, {"status": "baseline_high_agreement"}

    # Refit component-local regions only when a label actually had evidence of a split.
    split, count = split_component_patches(segmented_mesh)
    proposals = []
    if count:
        from csg.graph_construct import prepare_patch_graph
        from .boolean import classify_boolean_operations, reconstruct_csg_tree
        from .candidates import generate_primitive_candidates

        _, _, fitted, graph = prepare_patch_graph(split, min_faces=min_patch_faces)
        candidates = generate_primitive_candidates(fitted, graph, include_torus=include_torus)
        classify_boolean_operations(candidates, fitted)
        candidate, _, _ = reconstruct_csg_tree(candidates, fitted)
        if candidate["op"] != "EMPTY":
            proposals.append(("component_patch_refit", candidate))
    proposals.extend(("component_section_sweep", node) for node in component_section_hypotheses(target))

    def supported(node):
        lo, hi = _node_bounds(node)
        if np.any(lo < bounds[0]) or np.any(hi > bounds[1]):
            return False
        score = _score(node, probes)
        return score[0] >= baseline[0] + 0.004 and score[1] >= baseline[1] - 0.01

    screened = [(method, node) for method, node in proposals if supported(node)]
    footprint_unavailable = False
    if not screened and original["op"] != "EMPTY":
        try:
            for envelope in component_footprint_envelopes(target):
                clip = {"op": "INTERSECTION", "children": [original, envelope]}
                if supported(clip):
                    screened.append(("component_footprint_clip", clip))
        except ImportError:
            footprint_unavailable = True
    if not screened:
        report = {"status": "retained_fresh_baseline", "patch_splits": count}
        if footprint_unavailable:
            report["footprint_backend"] = "shapely_unavailable"
        return original, report

    confirmation = (_section_probes(target, bounds, 54, 768, 29) if section_backend else
                    _mesh_probes(target, bounds, resolution=54, samples=768, seed=29,
                                 relative_offset=0.002, adaptive=True))
    if confirmation is None:
        return original, {"status": "insufficient_confirmation_probes", "patch_splits": count}
    prior = _score(original, confirmation)
    best, best_iou = original, float(prior[0])
    report = {"status": "retained_fresh_baseline", "patch_splits": count}
    for method, node in screened:
        score = _score(node, confirmation)
        if score[0] >= prior[0] + 0.004 and score[0] > best_iou and score[1] >= prior[1] - 0.01:
            best, best_iou = node, float(score[0])
            report.update(status=method, confirmation_before=prior.tolist(), confirmation_after=score.tolist())
    if best is not original:
        common = np.stack((target.bounds, _node_bounds(original), _node_bounds(best)))
        extent = np.stack((common[:, 0].min(axis=0), common[:, 1].max(axis=0)))
        axes, pitch = _voxel_axes(extent, 96)
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        occupied = (_section_occupancy(target, axes, pitch) if section_backend else
                    _mesh_contains_grid(target, axes, pitch))
        if occupied is None or not occupied.any():
            return original, {"status": "no_confirmation_occupancy", "patch_splits": count}

        def iou(node):
            predicted = csg_contains(node, points)
            return np.count_nonzero(occupied & predicted) / np.count_nonzero(occupied | predicted)
        before, after = iou(original), iou(best)
        if after < before + 0.002 or (before >= 0.98 and report["status"] == "component_section_sweep"):
            return original, {"status": "retained_by_fine_grid", "patch_splits": count}
        report.update(voxel_iou_96_before=float(before), voxel_iou_96_after=float(after),
                      validation_backend="section_crossings" if section_backend else "ray")
        method = report["status"]
        if method in {"component_section_sweep", "component_footprint_clip"}:
            previous_score = _score(best, confirmation)
            best_fine = after
            # Keep the previously accepted candidate unless curve recovery is
            # supported by the same occupancy and boundary checks.
            for kind, feature in _profile_feature_candidates(best, target, method):
                score = _score(feature, confirmation)
                if score[0] < previous_score[0] - 0.002 or score[1] < previous_score[1] - 0.005:
                    continue
                fine = iou(feature)
                equivalent = kind == "analytic_footprint_clip" and fine >= best_fine - 0.0002
                if kind == "analytic_stock_extrusion":
                    equivalent = fine >= best_fine and np.all(score >= _score(best, confirmation))
                if fine > best_fine + 0.0005 or equivalent:
                    best, best_fine = feature, fine
                    report.update(status=kind, prior_component_method=method,
                                  prior_component_iou_96=float(after),
                                  voxel_iou_96_after=float(fine), confirmation_after=score.tolist())
    return best, report
