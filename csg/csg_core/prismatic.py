"""Recover a polygonal prism only when the source is a two-cap sweep."""

import numpy as np

from .candidates import EPSILON, _orthogonal_basis, _point_in_polygon, _simplify_polygon


MIN_PROFILE_AGREEMENT = 0.97


def prismatic_hypotheses(mesh, *, max_directions=None):
    """Yield two-cap sweeps and label whether the source proves the sweep.

    Non-exact hypotheses are approximations from an observed cap and must
    be compared with the previous CSG before replacing it.
    """
    if not mesh.is_volume:
        return
    vertices = np.asarray(mesh.vertices) - mesh.bounds.mean(axis=0)
    scale = float(np.linalg.norm(mesh.extents))
    tolerance = EPSILON * scale
    faces = mesh.faces
    triangles = vertices[faces]
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(first, second)
    edge_scale = np.maximum(np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1))
    area_roundoff = tolerance * edge_scale

    # An exact sweep must use a normal of the largest triangle as either its
    # cap normal or a wall normal. In the latter case the cap normal lies
    # among the other observed normals perpendicular to that triangle.
    normals = mesh.face_normals
    first_axis = normals[np.argmax(mesh.area_faces)]
    relevant = np.flatnonzero(np.abs(normals @ first_axis) <= EPSILON)
    directions = np.vstack((first_axis, normals[relevant]))
    dominant = np.argmax(np.abs(directions), axis=1)
    directions = directions * np.sign(directions[np.arange(len(directions)), dominant])[:, None]
    _, unique, inverse = np.unique(
        np.rint(directions / EPSILON), axis=0, return_index=True, return_inverse=True,
    )
    indices = np.sort(unique)
    if max_directions is not None and len(indices) > max_directions:
        weights = np.r_[mesh.area_faces.max(), mesh.area_faces[relevant]]
        areas = np.bincount(inverse.reshape(-1), weights=weights)
        by_area = np.argsort(-areas, kind="stable")
        # If the largest triangle is on a cap, its normal is the sweep
        # direction. It must survive the cap on alternative wall directions.
        primary = inverse.reshape(-1)[0]
        by_area = np.r_[primary, by_area[by_area != primary]]
        indices = unique[by_area[:max_directions]]
    strongest_caps = None
    for index in indices:
        axis = directions[index]
        if not np.any(axis):
            continue
        heights = vertices @ axis
        extent = np.array([heights.min(), heights.max()])
        if np.ptp(extent) <= 2.0 * tolerance:
            continue
        stations = heights[faces]
        on_lower = np.all(stations - extent[0] <= tolerance, axis=1)
        on_upper = np.all(extent[1] - stations <= tolerance, axis=1)
        if not on_lower.any() or not on_upper.any():
            continue
        walls = ~(on_lower | on_upper)
        exact = not np.any(np.abs(cross[walls] @ axis) > area_roundoff[walls])
        if exact:
            ir = _cap_ir(mesh, vertices, axis, extent, tolerance, faces[on_upper])
            if ir is not None and abs(ir[1] - mesh.volume) <= tolerance * mesh.area:
                yield ir[0], True
                return
        supported_area = float(mesh.area_faces[on_lower | on_upper].sum())
        if strongest_caps is None or supported_area > strongest_caps[0]:
            strongest_caps = supported_area, axis, extent, on_lower, on_upper
    if strongest_caps is not None:
        _, axis, extent, on_lower, on_upper = strongest_caps
        # Orient either observed cap as an upper cap for the same sweep.
        for normal, stations, cap in ((axis, extent, on_upper), (-axis, -extent[::-1], on_lower)):
            ir = _cap_ir(mesh, vertices, normal, stations, tolerance, faces[cap])
            if ir is not None:
                yield ir[0], False


def _cap_ir(mesh, vertices, axis, extent, tolerance, cap_faces):
    basis = np.column_stack(_orthogonal_basis(axis))
    # Interior triangulation edges cancel; preserve the directed boundary so
    # its winding also checks the outer vs hole interpretation.
    edges = np.stack([cap_faces, np.roll(cap_faces, -1, axis=1)], axis=-1).reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    boundary = edges[counts[inverse] == 1]
    if len(boundary) == 0 or len(np.unique(boundary)) != len(boundary):
        return None
    if not np.array_equal(np.sort(boundary[:, 0]), np.sort(boundary[:, 1])):
        return None
    successors = dict(boundary)
    polygons = []
    while successors:
        start = next(iter(successors))
        ring = [start]
        current = successors.pop(start)
        while current != start:
            ring.append(current)
            current = successors.pop(current)
        profile = _simplify_polygon(vertices[ring] @ basis, tolerance)
        if len(profile) < 3:
            return None
        polygons.append(profile)
    return _profile_ir(mesh.bounds.mean(axis=0), axis, basis, extent, polygons, directed=True)


def _profile_ir(origin, axis, basis, extent, polygons, *, directed):
    rings = []
    for polygon in polygons:
        x, y = polygon.T
        area = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) * 0.5
        if area == 0.0:
            return None
        rings.append((area, polygon))
    if not rings:
        return None
    rings.sort(key=lambda p: -abs(p[0]))
    parents = []
    depth = []
    section_area = 0.0
    for i, (area, polygon) in enumerate(rings):
        parent = next((j for j in range(i - 1, -1, -1)
                       if _point_in_polygon(polygon[:1], rings[j][1])[0]), None)
        level = 0 if parent is None else depth[parent] + 1
        if (area < 0) != bool(level % 2):
            if directed:
                return None
            rings[i] = -area, polygon[::-1]
            area = -area
        section_area += area
        parents.append(parent)
        depth.append(level)

    def extrusion(polygon):
        return {
            "op": "EXTRUSION",
            "parameters": {
                "axis_point": origin.tolist(), "axis": axis.tolist(),
                "basis": basis.tolist(), "extent": extent.tolist(),
                "polygon": polygon.tolist(),
            },
        }

    terms = []
    for i, (_, polygon) in enumerate(rings):
        if depth[i] % 2:
            continue
        solid = extrusion(polygon)
        holes = [extrusion(p) for (_, p), parent in zip(rings, parents) if parent == i]
        terms.append({"op": "DIFFERENCE", "children": [solid, *holes]} if holes else solid)
    root = terms[0] if len(terms) == 1 else {"op": "UNION", "children": terms}
    return root, section_area * np.ptp(extent)


def layered_prismatic_hypothesis(mesh):
    """Propose existing extrusions between observed parallel step planes."""
    if not mesh.is_volume:
        return None
    origin = mesh.bounds.mean(axis=0)
    axis = mesh.face_normals[np.argmax(mesh.area_faces)]
    tolerance = 1e-7 * float(np.linalg.norm(mesh.extents))
    heights = (np.asarray(mesh.vertices) - origin) @ axis
    face_heights = heights[mesh.faces]
    horizontal = np.ptp(face_heights, axis=1) <= tolerance
    vertical = np.abs(mesh.face_normals @ axis) <= 1e-5
    if mesh.area_faces[~(horizontal | vertical)].sum() > 0.005 * mesh.area:
        return None
    indices = np.flatnonzero(horizontal)
    centers = face_heights[indices].mean(axis=1)
    order = np.argsort(centers)
    breaks = np.flatnonzero(np.diff(centers[order]) > tolerance) + 1
    groups = np.split(order, breaks)
    stations = np.array([
        np.average(centers[group], weights=mesh.area_faces[indices[group]])
        for group in groups if mesh.area_faces[indices[group]].sum() >= 1e-4 * mesh.area
    ])
    if not 3 <= len(stations) <= 8:
        return None
    if stations[0] - heights.min() > tolerance or heights.max() - stations[-1] > tolerance:
        return None

    basis = np.column_stack(_orthogonal_basis(axis))
    terms, volume = [], 0.0
    for lower, upper in zip(stations[:-1], stations[1:]):
        section = mesh.section(plane_origin=origin + (lower + upper) * 0.5 * axis, plane_normal=axis)
        if section is None or not section.is_closed:
            return None
        polygons = [_simplify_polygon((ring[:-1] - origin) @ basis, tolerance) for ring in section.discrete]
        if not polygons or any(len(polygon) < 3 for polygon in polygons):
            return None
        profile = _profile_ir(origin, axis, basis, np.array([lower, upper]), polygons, directed=False)
        if profile is None:
            return None
        term, layer_volume = profile
        terms.append(term)
        volume += layer_volume
    # The ratio of the smaller to the larger volume bounds IoU from above.
    if min(volume, mesh.volume) < MIN_PROFILE_AGREEMENT * max(volume, mesh.volume):
        return None
    return {"op": "UNION", "children": terms}


def component_support_axes(mesh):
    """Yield distinct plane normals ranked by the area supporting them."""
    normals = mesh.face_normals
    dominant = np.argmax(np.abs(normals), axis=1)
    directions = normals * np.sign(normals[np.arange(len(normals)), dominant])[:, None]
    _, indices, groups = np.unique(
        np.round(directions, 5), axis=0, return_index=True, return_inverse=True,
    )
    weights = np.bincount(groups.reshape(-1), weights=mesh.area_faces)
    tried = []
    for index in np.argsort(-weights, kind="stable"):
        if weights[index] < 0.015 * mesh.area or len(tried) == 3:
            break
        axis = directions[indices[index]]
        if any(abs(float(axis @ previous)) > 1.0 - 1e-5 for previous in tried):
            continue
        tried.append(axis)
        yield axis


def component_section_hypotheses(mesh):
    """Propose independent profiles between planes observed on the source mesh.

    A cap or wall can span more than one component without giving those
    components the same profile. Planes are area-supported and every slab
    uses its own section with distinct outer loops and holes. These are
    approximations until an independent mesh check confirms the result.
    """
    origin = mesh.bounds.mean(axis=0)
    vertices = np.asarray(mesh.vertices) - origin
    tolerance = 1e-6 * float(np.linalg.norm(mesh.extents))
    for axis in component_support_axes(mesh):
        heights = vertices @ axis
        lower, upper = heights.min(), heights.max()
        face_heights = heights[mesh.faces]
        horizontal = np.flatnonzero(np.ptp(face_heights, axis=1) <= tolerance)
        centers = face_heights[horizontal].mean(axis=1)
        order = np.argsort(centers)
        breaks = np.flatnonzero(np.diff(centers[order]) > tolerance) + 1
        stations = [lower]
        for group in np.split(order, breaks):
            areas = mesh.area_faces[horizontal[group]]
            if areas.sum() < 0.001 * mesh.area:
                continue
            station = float(np.average(centers[group], weights=areas))
            if station - stations[-1] > tolerance and upper - station > tolerance:
                stations.append(station)
        stations.append(upper)
        if not 2 <= len(stations) <= 12:
            continue
        basis = np.column_stack(_orthogonal_basis(axis))
        terms, volume = [], 0.0
        for lo, hi in zip(stations[:-1], stations[1:]):
            section = mesh.section(plane_origin=origin + (lo + hi) * 0.5 * axis, plane_normal=axis)
            if section is None or not section.is_closed:
                break
            polygons = [_simplify_polygon((ring[:-1] - origin) @ basis, tolerance)
                        for ring in section.discrete]
            if not polygons or any(len(polygon) < 3 for polygon in polygons):
                break
            profile = _profile_ir(origin, axis, basis, np.array([lo, hi]), polygons, directed=False)
            if profile is None:
                break
            term, layer_volume = profile
            terms.append(term)
            volume += layer_volume
        if len(terms) != len(stations) - 1 or min(volume, mesh.volume) < 0.85 * max(volume, mesh.volume):
            continue
        yield terms[0] if len(terms) == 1 else {"op": "UNION", "children": terms}


def component_footprint_envelopes(mesh):
    """Extrude source silhouettes to bound overextended component hypotheses."""
    from shapely import polygons, union_all
    from shapely.geometry import Polygon

    origin = mesh.bounds.mean(axis=0)
    vertices = np.asarray(mesh.vertices) - origin
    scale = float(np.linalg.norm(mesh.extents))
    tolerance = 1e-6 * scale
    min_area = 1e-8 * scale ** 2
    for axis in component_support_axes(mesh):
        basis = np.column_stack(_orthogonal_basis(axis))
        faces = mesh.faces[mesh.face_normals @ axis > 1e-6]
        projection = union_all(polygons((vertices @ basis)[faces]), grid_size=tolerance * 0.1)
        parts = [projection] if projection.geom_type == "Polygon" else getattr(projection, "geoms", ())
        rings = []
        for part in parts:
            if part.geom_type != "Polygon" or part.area < min_area:
                continue
            simplified = part.simplify(tolerance, preserve_topology=True)
            rings.append(np.asarray(simplified.exterior.coords)[:-1])
            rings.extend(np.asarray(hole.coords)[:-1] for hole in simplified.interiors if Polygon(hole).area >= min_area)
        heights = vertices @ axis
        extent = np.array([heights.min() - tolerance, heights.max() + tolerance])
        profile = _profile_ir(origin, axis, basis, extent, rings, directed=False)
        if profile is not None:
            yield profile[0]
