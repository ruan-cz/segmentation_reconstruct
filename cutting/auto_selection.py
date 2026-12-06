"""Deterministic candidate ordering and geometry checks for unattended cuts."""

from collections import Counter, defaultdict

import numpy as np

from cutting.surface import ReferenceSurface, SurfaceCutError
from patch_segment.surface_fitting import ANALYTIC_METHODS
from utils.mesh_utils import connect_edge_to_line


MAX_TRIALS = 8
MIN_CHILD_AREA_RATIO = 1e-4


def concave_face_pairs(pm, lines):
    """Use source face pairs so subedges survive trial retriangulation."""
    pairs = set()
    for guide in lines:
        for a, b in zip(guide, guide[1:]):
            owners = pm._edge_faces.get(tuple(sorted((a, b))), ())
            if len(owners) == 2:
                pairs.add(tuple(sorted(owners)))
    return pairs


def rank_references(pm, guides, segment_owners):
    """Prefer common supports, then diversify across guides within each tier."""
    line_owners = [set().union(*owners) for owners in segment_owners]
    support_counts = Counter(patch for owners in line_owners for patch in owners)
    scale = float(np.linalg.norm(np.ptp(pm.v, axis=0)))
    tolerance = max(1e-7*scale, 100*np.finfo(float).eps*np.max(abs(pm.v)))
    surfaces = {}
    ranked = []
    for line_id, (guide, owners) in enumerate(zip(guides, segment_owners)):
        common = set.intersection(*owners) if len(owners) > 1 else set()
        shared = common | {p for p in line_owners[line_id] if support_counts[p] > 1}
        closed = guide[0] == guide[-1]
        vertices = guide[:-1] if closed else guide
        if len(vertices) < (3 if closed else 2) or len(set(vertices)) != len(vertices):
            continue
        points = pm.v[guide]
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        local = []
        for patch in sorted(owners[0] | owners[-1] | shared):
            node = pm.graph.nodes[patch]
            kind = node['type']
            if closed and kind not in {'Plane', 'Cylinder'}:
                continue
            if patch not in surfaces:
                try:
                    surfaces[patch] = ReferenceSurface(kind, node['params'])
                except SurfaceCutError:
                    surfaces[patch] = None
            surface = surfaces[patch]
            if surface is None:
                continue
            residuals = abs(surface.values(points if closed else points[[0, -1]]))
            error = float(np.max(residuals))
            if not np.isfinite(error) or error > tolerance:
                continue
            local.append((patch not in shared, error, patch))
        depth = Counter()
        for ordinary, error, patch in sorted(local):
            ranked.append((ordinary, depth[ordinary], -length, error, line_id, patch))
            depth[ordinary] += 1
    return [(line_id, patch, not ordinary)
            for ordinary, _, _, _, line_id, patch in sorted(ranked)]


def _certified_hole_faces(pm):
    provenance = getattr(pm, '_hole_provenance', None)
    return provenance['face_hole_ids'] if provenance and provenance['features'] else ()


def _check_hole_partition(holes, groups):
    if not holes:
        return
    seen = set()
    for sources in groups:
        ids = {hole for source in np.unique(sources) for hole in holes[source]}
        if ids & seen:
            raise SurfaceCutError('auto_split_hole', 'Trial splits a certified hole surface')
        seen.update(ids)


def validate_graph_cut(pm, children):
    """Check an edge-only proposal before committing it to the hierarchy."""
    groups = []
    for child in children:
        sources = np.asarray(child['source_faces'], dtype=int)
        if (sources.shape != (len(child['f']),) or not len(sources) or
                sources.min() < 0 or sources.max() >= len(pm.f)):
            raise SurfaceCutError('auto_invalid_sources', 'Missing graph-cut face provenance')
        if not np.array_equal(child['v'][child['f']], pm.v[pm.f[sources]]):
            raise SurfaceCutError('geometry_changed', 'Graph cut changed source triangles')
        groups.append(sources)
    if np.any(np.bincount(np.concatenate(groups), minlength=len(pm.f)) != 1):
        raise SurfaceCutError('geometry_changed', 'Graph cut lost or duplicated source triangles')
    _check_hole_partition(_certified_hole_faces(pm), groups)

    minimum = MIN_CHILD_AREA_RATIO*float(pm.f_area.sum())
    small = [sources for sources in groups if pm.f_area[sources].sum() < minimum]
    if not small:
        return
    owner = np.empty(len(pm.f), dtype=int)
    for index, sources in enumerate(groups):
        owner[sources] = index
    small_owners = {owner[sources[0]] for sources in small}
    for faces in pm._edge_faces.values():
        adjacent = {owner[face] for face in faces}
        if len(adjacent) > 1 and adjacent & small_owners:
            raise SurfaceCutError('auto_sliver', 'Graph cut detaches a negligible-area child')


def score_cut(pm, children, patch, concave_pairs, guide_pairs):
    """Return an ordering for a valid split, or raise a candidate rejection."""
    if len(children) < 2:
        raise SurfaceCutError('auto_no_split', 'Fewer than two connected parts')
    area_by_source = np.zeros(len(pm.f))
    source_groups = []
    analytic = {p for p, node in pm.graph.nodes(data=True) if node.get('type') in ANALYTIC_METHODS}
    support_areas = defaultdict(list)
    part_scores = []
    retained = set()
    face_count = len(pm.f)
    concave_keys = [a*face_count+b for a, b in concave_pairs]
    total_area = float(pm.f_area.sum())
    for child in children:
        faces, vertices = child['f'], child['v']
        sources = np.asarray(child.get('source_faces', ()), dtype=int)
        if (sources.shape != (len(faces),) or not len(sources) or
                sources.min() < 0 or sources.max() >= len(pm.f)):
            raise SurfaceCutError('auto_invalid_sources', 'Missing trial face provenance')
        triangles = vertices[faces]
        area = .5*np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                         triangles[:, 2]-triangles[:, 0]), axis=1)
        if (not np.isfinite(area).all() or np.any(area <= 0)
                or area.sum() < MIN_CHILD_AREA_RATIO*total_area):
            raise SurfaceCutError('auto_sliver', 'Degenerate faces or negligible child area')
        owners, inverse = np.unique(pm.f2patch[sources], return_inverse=True)
        if len(owners) == 1 and owners[0] == patch:
            raise SurfaceCutError('auto_reference_only', 'A child contains only the reference patch')
        for owner, subtotal in zip(owners, np.bincount(inverse, weights=area)):
            if owner in analytic:
                support_areas[owner].append(subtotal)
        area_by_source += np.bincount(sources, weights=area, minlength=len(pm.f))
        source_groups.append(sources)

        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        ordered = edges[order]
        adjacent = np.all(ordered[1:] == ordered[:-1], axis=1)
        if np.any(adjacent[1:] & adjacent[:-1]):
            raise SurfaceCutError('non_manifold_result', 'More than two owners on a child edge')
        shared_edge = np.flatnonzero(adjacent)
        a = sources[order[shared_edge] // 3]
        b = sources[order[shared_edge+1] // 3]
        lower, upper = np.minimum(a, b), np.maximum(a, b)
        is_concave = np.isin(lower*face_count+upper, concave_keys)
        retained.update(zip(lower[is_concave], upper[is_concave]))
        concave = ordered[shared_edge[is_concave]]
        _, chains = connect_edge_to_line(concave)
        edge_vertices = vertices[concave]
        length = float(np.linalg.norm(edge_vertices[:, 1]-edge_vertices[:, 0], axis=1).sum())
        part_scores.append((len(chains), len(owners), length))

    if not np.allclose(area_by_source, pm.f_area, rtol=1e-8, atol=1e-14*pm.f_area.max()):
        raise SurfaceCutError('geometry_changed', 'Trial did not preserve source triangle areas')
    _check_hole_partition(_certified_hole_faces(pm), source_groups)
    if not guide_pairs or guide_pairs & retained:
        raise SurfaceCutError('auto_guide_retained', 'Trial did not separate the whole guide')
    easiest = min(part_scores)
    extra_supports = 0
    split_area = 0.
    for amounts in support_areas.values():
        threshold = max(sum(amounts)*1e-8, total_area*1e-12)
        significant = [area for area in amounts if area > threshold]
        if len(significant) > 1:
            extra_supports += len(significant)-1
            split_area += sum(significant)-max(significant)
    return (easiest[0], len(children), extra_supports, split_area/total_area,
            sum(part[2] for part in part_scores), easiest[1], easiest[2])
