"""Recover circular profiles and constant-radius rim rounds from sweep evidence."""

import numpy as np

from .candidates import _fit_circle_2d, _orthogonal_basis, _point_in_polygon, _simplify_polygon


def _section_rings(mesh, origin, axis, basis, station, tolerance):
    section = mesh.section(plane_origin=origin + station * axis, plane_normal=axis)
    if section is None or not section.is_closed:
        return []
    rings = [_simplify_polygon((ring[:-1] - origin) @ basis, tolerance)
             for ring in section.discrete]
    rings = [ring for ring in rings if len(ring) >= 3]
    return sorted(rings, key=lambda ring: -np.linalg.norm(np.ptp(ring, axis=0)))


def _disk_hull_residual(points, centers, radii, inset=0.0):
    direction = centers[1] - centers[0]
    radius_change = radii[1] - radii[0]
    relative = points - centers[0]
    base_radius = radii[0] - inset
    weight = (relative @ direction + base_radius * radius_change) / (
        direction @ direction - radius_change ** 2
    )
    weight = np.clip(weight, 0, 1)
    return np.linalg.norm(relative - weight[:, None] * direction, axis=1) - (
        base_radius + weight * radius_change
    )


def _disk_hull(ring, length_scale):
    from scipy.spatial import ConvexHull, QhullError

    centered = ring - ring.mean(axis=0)
    _, _, directions = np.linalg.svd(centered, full_matrices=False)
    heights = centered @ directions[0]
    lower, upper = heights.min(), heights.max()
    end_width = 0.16 * (upper - lower)
    left, right = ring[heights < lower + end_width], ring[heights > upper - end_width]
    if min(len(left), len(right)) < 8:
        return None
    try:
        (c0, r0), (c1, r1) = _fit_circle_2d(left), _fit_circle_2d(right)
    except ValueError:
        return None
    centers, radii = np.stack((c0, c1)), np.array([r0, r1])
    if abs(r1 - r0) >= np.linalg.norm(c1 - c0) or radii.min() < 0.015 * length_scale:
        return None
    if np.max(np.abs(_disk_hull_residual(ring, centers, radii))) > 0.001 * length_scale:
        return None
    # Reject a concave outline whose sampled vertices happen to lie near the hull.
    x, y = ring.T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    try:
        hull_area = ConvexHull(ring).volume
    except QhullError:
        return None
    if area < 0.995 * hull_area:
        return None
    return centers, radii


def rim_profile(parameters, inset=0.0):
    """Return the tangent lines and circular arcs of the two-disk hull."""
    a, b = np.asarray(parameters["profile_centers"])
    ra, rb = np.asarray(parameters["profile_radii"]) - inset
    distance = np.linalg.norm(b - a)
    u = (b - a) / distance
    v = np.array([-u[1], u[0]])
    slope = (ra - rb) / distance
    side = np.sqrt(1 - slope**2)
    down, up = slope * u - side * v, slope * u + side * v
    return [
        np.stack((a + ra * down, b + rb * down)),
        np.stack((b + rb * down, b + rb * u, b + rb * up)),
        np.stack((b + rb * up, a + ra * up)),
        np.stack((a + ra * up, a - ra * u, a + ra * down)),
    ]


def sample_profile(segments, count=64):
    """Tessellate an ordered profile of line and three-point arc segments."""
    points = []
    for segment in segments:
        if len(segment) == 2:
            points.append(segment[:1])
            continue
        center, radius, start, sweep = profile_arc_parameters(segment)
        steps = max(2, int(np.ceil(abs(sweep) * count / (2 * np.pi) - 1e-10)))
        theta = start + np.arange(steps) * sweep / steps
        arc = center + radius * np.column_stack((np.cos(theta), np.sin(theta)))
        arc[0] = segment[0]
        points.append(arc)
    return np.concatenate(points)


def closed_profile_segments(segments):
    """Drop a collapsed straight out-and-back at the sketch seam.

    A fitting tolerance can leave two almost identical endpoints on either
    side of the seam. Keep the start of the first surviving edge and close
    the preceding line onto it, so OCCT and OpenSCAD use the same wire.
    """
    if len(segments) < 5 or any(len(segments[i]) != 2 for i in (-2, -1, 0)):
        return segments
    left, tip = np.asarray(segments[-1], dtype=float)
    start, right = np.asarray(segments[0], dtype=float)
    if not np.array_equal(tip, start) or np.linalg.norm(left - right) >= 1e-5 * np.linalg.norm(tip - left):
        return segments
    return [*segments[1:-2], [segments[-2][0], segments[1][0]]]


def profile_arc_parameters(segment):
    """Return center, radius, start angle and signed sweep of a three-point arc."""
    segment = np.asarray(segment, dtype=float)
    first = segment[0]
    center, radius = _fit_circle_2d(segment - first)
    center += first
    angles = np.arctan2(*(segment - center)[:, ::-1].T)
    sweep = (angles[2] - angles[0]) % (2 * np.pi)
    if (angles[1] - angles[0]) % (2 * np.pi) > sweep:
        sweep -= 2 * np.pi
    return center, radius, angles[0], sweep


def rim_contains(parameters, points, tolerance):
    axis = np.asarray(parameters["axis"])
    basis = np.asarray(parameters["basis"])
    lower, upper = parameters["extent"]
    radius = parameters["rim_radius"]
    relative = points - parameters["axis_point"]
    axial = relative @ axis
    depth = np.minimum(axial - lower, upper - axial)
    gap = np.maximum(0, radius - depth)
    inset = radius - np.sqrt(np.maximum(0, radius**2 - gap**2))
    centers = np.asarray(parameters["profile_centers"])
    radii = np.asarray(parameters["profile_radii"])
    return (depth >= -tolerance) & (
        _disk_hull_residual(relative @ basis, centers, radii, inset) <= tolerance
    )


def _planar_stations(mesh, heights, tolerance):
    triangles = heights[mesh.faces]
    flat = np.flatnonzero(np.ptp(triangles, axis=1) < tolerance)
    offsets = triangles[flat].mean(axis=1)
    order = np.argsort(offsets)
    groups = np.split(order, np.flatnonzero(np.diff(offsets[order]) > tolerance) + 1)
    for group in groups:
        selected = flat[group]
        areas = mesh.area_faces[selected]
        if areas.sum() > 0.0005 * mesh.area:
            yield float(np.average(offsets[group], weights=areas)), selected


def rounded_rim_hypotheses(mesh, axes):
    """Fit both rim radii from cap and wall evidence, preserving supported bores."""
    origin = mesh.bounds.mean(axis=0)
    scale = float(np.linalg.norm(mesh.extents))
    tolerance = 1e-5 * scale
    for axis in axes:
        basis = np.column_stack(_orthogonal_basis(axis))
        heights = (mesh.vertices - origin) @ axis
        lo, hi = heights.min(), heights.max()
        thick = hi - lo
        rings = _section_rings(mesh, origin, axis, basis, (lo + hi) / 2, tolerance)
        if not rings:
            continue
        disk_hull = _disk_hull(rings[0], scale)
        if disk_hull is None:
            continue
        centers, radii = disk_hull
        # Equal inward offsets on both caps give the radius independently.
        cap_offsets = []
        stations = list(_planar_stations(mesh, heights, tolerance))
        for cap in (lo, hi):
            faces = [ids for height, ids in stations if abs(height - cap) < tolerance]
            if not faces:
                break
            vertices = np.unique(mesh.faces[np.concatenate(faces)])
            coords = (mesh.vertices[vertices] - origin) @ basis
            cap_offsets.append(-float(np.max(_disk_hull_residual(coords, centers, radii))))
        if len(cap_offsets) != 2 or abs(cap_offsets[0] - cap_offsets[1]) > 0.001 * scale:
            continue
        radius = float(np.mean(cap_offsets))
        if not 0.004 * scale < radius < min(0.45 * thick, 0.6 * radii.min()):
            continue
        for station in (lo + 0.25 * radius, hi - 0.25 * radius):
            probe = _section_rings(mesh, origin, axis, basis, station, tolerance)
            inset = radius * (1 - np.sqrt(1 - 0.75**2))
            if not probe or np.max(np.abs(
                _disk_hull_residual(probe[0], centers, radii) + inset
            )) > 0.002 * scale:
                break
        else:
            p = {"axis": axis.tolist(), "axis_point": origin.tolist(), "basis": basis.tolist(),
                 "extent": [float(lo), float(hi)], "profile_centers": centers.tolist(),
                 "profile_radii": radii.tolist(), "rim_radius": radius}
            solid = {"op": "RIM_FILLET_EXTRUSION", "parameters": p}
            cutters = []
            for ring in rings[1:]:
                # A planar patch entirely inside this loop is the blind floor.
                floors = []
                for height, ids in stations:
                    if lo + tolerance < height < hi - tolerance:
                        vertices = np.unique(mesh.faces[ids])
                        coords = (mesh.vertices[vertices] - origin) @ basis
                        if np.mean(_point_in_polygon(coords, ring)) > 0.5:
                            normal = np.sum(mesh.face_normals[ids] @ axis * mesh.area_faces[ids])
                            floors.append((height, normal))
                if len(floors) > 1:
                    break
                cut_lo, cut_hi = lo - tolerance, hi + tolerance
                if floors:
                    height, normal = floors[0]
                    if normal > 0:
                        cut_lo = height
                    else:
                        cut_hi = height
                cutters.append({"op": "EXTRUSION", "parameters": {
                    "axis": p["axis"], "axis_point": p["axis_point"], "basis": p["basis"],
                    "extent": [float(cut_lo), float(cut_hi)], "polygon": ring.tolist(),
                }})
            else:
                yield {"op": "DIFFERENCE", "children": [solid, *cutters]} if cutters else solid


def _constrained_arc(points, tolerance):
    """Fit a circle through the observed endpoints with one free center coordinate."""
    start, end = points[[0, -1]]
    midpoint = (start + end) / 2
    delta = end - start
    length = np.linalg.norm(delta)
    if length < 10 * tolerance:
        return None
    normal = np.array([-delta[1], delta[0]]) / length
    local = points - midpoint
    height = local @ normal
    denominator = 2 * (height @ height)
    if denominator <= tolerance**2 or np.max(np.abs(height)) < 4 * tolerance:
        return None
    center = midpoint + normal * (height @ (np.sum(local**2, axis=1) - length**2 / 4) / denominator)
    vectors = points - center
    radii = np.linalg.norm(vectors, axis=1)
    if np.max(np.abs(radii - radii[0])) > tolerance:
        return None
    angles = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
    steps = np.diff(angles)
    sweep = angles[-1] - angles[0]
    if abs(sweep) > np.pi + 1e-5 or np.any(steps * sweep <= 0):
        return None
    mid = (angles[0] + angles[-1]) / 2
    return np.stack((start, center + radii[0] * np.array([np.cos(mid), np.sin(mid)]), end))


def _profile_segments(polygon, tolerance):
    # Start at the largest turn to avoid splitting an arc through its middle.
    edges = np.roll(polygon, -1, axis=0) - polygon
    directions = edges / np.linalg.norm(edges, axis=1)[:, None]
    start = np.argmin(np.sum(directions * np.roll(directions, 1, axis=0), axis=1))
    ring = np.roll(polygon, -start, axis=0)
    ring = np.vstack((ring, ring[0]))
    segments = []
    i = 0
    while i < len(polygon):
        far = i + 1
        fitted = None
        # Look past short chords left by triangulation on the same surface.
        for end in range(i + 5, min(len(polygon), i + 64) + 1):
            arc = _constrained_arc(ring[i:end + 1], tolerance)
            if arc is not None:
                fitted, far = arc, end
            elif fitted is not None:
                break
        segments.append(ring[i:far + 1] if fitted is None else fitted)
        i = far
    return segments


def circular_sketch(polygon):
    """Recognize a fully sampled circle while leaving arc-and-line profiles alone."""
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 12:
        return None
    try:
        center, radius = _fit_circle_2d(points)
    except ValueError:
        return None
    if radius <= 0:
        return None
    u, v = (points - center).T
    if np.max(np.abs(np.hypot(u, v) - radius)) > 0.006 * radius:
        return None
    angles = np.sort(np.arctan2(v, u))
    if np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])) > np.deg2rad(20):
        return None
    area = abs(u @ np.roll(v, -1) - v @ np.roll(u, -1)) / 2
    if abs(area / (np.pi * radius**2) - 1) > 0.008:
        return None
    # Keep the measured section area when replacing its tessellated outline.
    return center, float(np.sqrt(area / np.pi))


def fit_profile_arcs(node, scale):
    """Replace tessellated profile runs with lines and certified circular arcs."""
    if "children" in node:
        return {**node, "children": [fit_profile_arcs(child, scale) for child in node["children"]]}
    if node["op"] != "EXTRUSION":
        return node
    from shapely.geometry import Polygon

    original = Polygon(node["parameters"]["polygon"])
    tolerance = 8e-5 * scale
    reduced = original.simplify(tolerance, preserve_topology=True)
    if not reduced.is_valid or reduced.is_empty:
        return node
    ring = np.asarray(reduced.exterior.coords)[:-1]
    if len(ring) >= 12:
        try:
            center, radius = _fit_circle_2d(ring)
        except ValueError:
            return node
        radii = np.linalg.norm(ring - center, axis=1)
        area = np.pi * radius**2
        if (abs(reduced.area - area) <= 0.004 * area
                and np.max(np.abs(radii - radius)) <= tolerance):
            p = node["parameters"]
            axis_point = np.asarray(p["axis_point"]) + center @ np.asarray(p["basis"]).T
            return {"op": "CYLINDER", "parameters": {"axis_point": axis_point.tolist(),
                                                       "axis": p["axis"], "extent": p["extent"],
                                                       "radius": radius}}
    segments = _profile_segments(ring, tolerance)
    if any(len(segment) == 3 for segment in segments):
        sampled = sample_profile(segments, count=128)
        analytic = Polygon(sampled)
        if analytic.is_valid and original.symmetric_difference(analytic).area <= tolerance * original.length * 2:
            return {**node, "parameters": {**node["parameters"], "polygon": sampled.tolist(),
                                           "profile_segments": [segment.tolist() for segment in segments]}}
    return {**node, "parameters": {**node["parameters"], "polygon": ring.tolist()}}


def _circular_rings(rings, scale):
    for ring in rings[1:]:
        if len(ring) < 10:
            continue
        try:
            center, radius = _fit_circle_2d(ring)
        except ValueError:
            continue
        error = np.linalg.norm(np.linalg.norm(ring - center, axis=1) - radius) / np.sqrt(len(ring))
        if 0.006 * scale < radius < 0.2 * scale and error < 0.035 * radius:
            yield center, radius


def countersunk_hypotheses(mesh, axes):
    """Trace circular cap bores across a supported web and fit a cylinder and flare."""
    from scipy.optimize import least_squares

    origin = mesh.bounds.mean(axis=0)
    scale = np.linalg.norm(mesh.extents)
    tolerance = 1e-5 * scale
    for direction in axes:
        for axis in (direction, -direction):
            basis = np.column_stack(_orthogonal_basis(axis))
            heights = (mesh.vertices - origin) @ axis
            start = heights.min()
            stations = (height for height, _ in _planar_stations(mesh, heights, tolerance))
            end = next((height for height in stations if height > start + 0.015 * scale), None)
            if end is None or end - start > 0.2 * scale:
                continue
            depth = end - start
            fractions = np.linspace(0.004, 0.996, 13)
            sections = [_section_rings(mesh, origin, axis, basis, start + t * depth, tolerance)
                        for t in fractions]
            circles = [list(_circular_rings(rings, scale)) for rings in sections]
            for center, radius in circles[0]:
                track = []
                for group in circles:
                    nearby = [r for c, r in group if np.linalg.norm(c - center) < 0.06 * radius]
                    if len(nearby) != 1:
                        break
                    track.append(nearby[0])
                if len(track) != len(fractions) or track[-1] < 1.15 * track[0]:
                    continue
                track = np.asarray(track) / depth
                guess = [track[0], 0.6, np.clip((track[-1] - track[0]) / 0.4, 0.1, 4.0)]
                fit = least_squares(lambda p: p[0] + p[2] * np.maximum(0, fractions - p[1]) - track,
                                    guess, bounds=([0, 0.15, 0.1], [np.inf, 0.85, 4.0]))
                r, shoulder, slope = fit.x
                if np.max(np.abs(fit.fun)) > 0.05 * r:
                    continue
                profile = [[0, start - tolerance], [r * depth, start - tolerance],
                           [r * depth, start + shoulder * depth],
                           [(r + slope * (1 - shoulder)) * depth, end],
                           [(r + slope * (1 - shoulder)) * depth, end + tolerance], [0, end + tolerance]]
                yield {"op": "REVOLVED_PROFILE", "parameters": {
                    "axis": axis.tolist(), "axis_point": (origin + center @ basis.T).tolist(),
                    "profile": np.asarray(profile).tolist(),
                }}
