"""Conservative face-label optimization on the original mesh edge graph."""
from utils.seg_timing import timed
import copy
from collections import defaultdict
from itertools import combinations

import networkx as nx
import numpy as np

from patch_graph.region_topology import signature
from patch_segment.surface_fitting import (
    ANALYTIC_METHODS, SurfaceFitter, SURFACE_METHODS, TERMINAL_FIT_THRESHOLD,
)
from primitive_fitting.parameters import named_parameters
from primitive_fitting.spline_extrusion import surface_residuals


@timed('boundary.recover_planar_ends')
def recover_planar_ends(border_type):
    """Recover certified end planes from unfitted patches after cutting stalls."""
    from cutting.components import face_components

    pm = border_type.patch_mesh
    mixed = {patch for patch, node in pm.graph.nodes(data=True) if node['type'] == 'Others'}
    if not mixed:
        return False
    scale = float(np.linalg.norm(np.ptp(pm.v, axis=0)))
    tolerance = max(1e-7 * scale, 64 * np.spacing(np.abs(pm.v).max()))
    barriers = defaultdict(list)
    for edge, owners in pm._edge_faces.items():
        if len(owners) != 2:
            continue
        first, second = owners
        patch = pm.f2patch[first]
        if patch in mixed and patch == pm.f2patch[second]:
            if pm.f_normal[first] @ pm.f_normal[second] < 1.0 - 1e-8:
                barriers[patch].append(edge)

    patches = dict(pm.patch2f)
    models = {patch: {key: node[key] for key in ('type', 'params', 'fit_rate')}
              for patch, node in pm.graph.nodes(data=True)}
    next_patch = max(patches) + 1
    for patch in sorted(mixed):
        faces = np.asarray(patches[patch], dtype=int)
        min_area = 0.05 * pm.f_area[faces].sum()
        points = pm.v[np.unique(pm.f[faces])]
        cap_regions = []
        for group in face_components(pm.f[faces], barriers[patch]):
            group = faces[group]
            area = pm.f_area[group]
            if len(group) < 3 or area.sum() < min_area:
                continue
            seed = group[np.argmax(area)]
            normal = pm.f_normal[seed]
            station = pm.f_center[seed] @ normal
            if np.max(np.abs(pm.v[pm.f[group]] @ normal - station)) > tolerance:
                continue
            heights = points @ normal
            if heights.max() - station <= tolerance:
                cap_regions.append((group, normal, station))
        opposed = {
            index for first, second in combinations(range(len(cap_regions)), 2)
            if cap_regions[first][1] @ cap_regions[second][1] <= -1.0 + 1e-8
            for index in (first, second)
        }
        if not opposed:
            continue
        caps = [cap_regions[index] for index in sorted(opposed)]
        remaining = np.setdiff1d(faces, np.concatenate([group for group, _, _ in caps]))
        groups = [
            (group, dict(type='Plane', params=named_parameters('Plane', np.r_[normal, -station]), fit_rate=1.))
            for group, normal, station in caps
        ]
        groups.extend((remaining[group], models[patch]) for group in face_components(pm.f[remaining]))
        for patch_id, (group, model) in zip([patch, *range(next_patch, next_patch + len(groups)-1)], groups):
            patches[patch_id] = group.tolist()
            models[patch_id] = model
        next_patch += len(groups) - 1

    if len(patches) == len(pm.patch2f):
        return False
    pm.set_partition(patches)
    pm.construct_graph()
    for patch, node in pm.graph.nodes(data=True):
        node.update(models[patch], fitted_version=node['version'])
    border_type.get_all_borders()
    return True


@timed('boundary.reconcile')
def reconcile_surface_labels(v, f, labels, parts):
    """Remove certified tessellation and artificial cut seams in surface labels."""
    import trimesh

    # Exact welding is only for adjacency. Keep coincident geometry and face
    # order intact in the exported mesh, and leave volumetric part IDs alone.
    vertices, inverse = np.unique(v, axis=0, return_inverse=True)
    faces = inverse[f]
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    pairs, edges = mesh.face_adjacency, mesh.face_adjacency_edges
    incident = faces[pairs]
    forward = np.any((incident == edges[:, None, :1])
                     & (np.roll(incident, -1, axis=2) == edges[:, None, 1:]), axis=2)
    distinct = np.any(np.sort(incident[:, 0], axis=1) != np.sort(incident[:, 1], axis=1), axis=1)
    valid = distinct & (forward[:, 0] != forward[:, 1])
    pairs, edges = pairs[valid], edges[valid]
    cut = parts[pairs[:, 0]] != parts[pairs[:, 1]]
    labels = labels.copy()
    regions = {int(p): np.flatnonzero(labels == p) for p in np.unique(labels)}
    fitting = SurfaceFitter(vertices, faces, threshold=TERMINAL_FIT_THRESHOLD)
    fits = {}

    def model(patch):
        if patch not in fits:
            fits[patch] = fitting.fit(regions[patch], allow_spline=False)
        return fits[patch]

    def supports(source, target, *, at_apex=False):
        node = model(source)
        kind, params = node['type'], node['params']
        if kind not in ANALYTIC_METHODS:
            return False
        own = vertices[np.unique(faces[regions[source]])]
        other = vertices[np.unique(faces[regions[target]])]
        # Use the fitted patch's measured worst vertex error as the tolerance.
        # The spacing term covers evaluation roundoff on exact planar data.
        spacing = np.spacing(max(np.abs(own).max(), np.abs(other).max()))
        limit = fitting.analytic_distances(kind, params, own).max() + spacing
        if at_apex and np.linalg.norm(other - params[:3], axis=1).min() > limit:
            return False
        return np.isfinite(limit) and np.all(
            fitting.analytic_distances(kind, params, other) <= limit
        )

    def merge(source, target):
        labels[regions[target]] = source
        regions[source] = np.sort(np.r_[regions[source], regions.pop(target)])
        fits.pop(source, None)
        fits.pop(target, None)

    # A chordal triangle near a cone tip can have a steep facet normal even
    # though all three vertices lie on the cone. Require a vertex at the
    # fitted apex, since a true truncation stops short of it.
    for patch in tuple(regions):
        if len(regions[patch]) != 1:
            continue
        face = regions[patch][0]
        neighbors = pairs[np.any(pairs == face, axis=1)]
        if len(neighbors) != 3:
            continue
        adjacent = labels[neighbors[neighbors != face]]
        source = int(adjacent[0])
        if (source != patch and np.all(adjacent == source) and len(regions[source]) > 1
                and model(source)['type'] == 'Cone' and supports(source, patch, at_apex=True)):
            merge(source, patch)

    # Child parts are refitted independently. A small clipped region can fit
    # the wrong primitive even when every vertex also lies on its neighbor's
    # established support. Join only across an existing open cut interface.
    while True:
        neighbors = np.sort(labels[pairs], axis=1)
        interfaces = np.unique(neighbors[cut & (neighbors[:, 0] != neighbors[:, 1])], axis=0)
        for a, b in interfaces:
            source, target = sorted((int(a), int(b)), key=lambda p: (-len(regions[p]), p))
            shared = np.all(neighbors == (a, b), axis=1)
            normals = mesh.face_normals[pairs[shared]]
            first_normal = np.where(
                (labels[pairs[shared, 0]] == a)[:, None], normals[:, 0], normals[:, 1])
            second_normal = np.where(
                (labels[pairs[shared, 0]] == a)[:, None], normals[:, 1], normals[:, 0])
            samples = (vertices[edges[shared]].mean(axis=1), first_normal, second_normal)
            if (not fitting.accepts_seam(samples)
                    or not supports(source, target)
                    or fitting.has_supported_crease(samples, model(int(a)), model(int(b)))):
                continue
            node = model(source)
            if fitting.accepts_seam(samples, node['type'], node['params']):
                merge(source, target)
                break
        else:
            break
    return np.unique(labels, return_inverse=True)[1]


@timed('boundary.curvature')
def _curvature(pm, adjacency):
    """Geometry-only normal variation, excluding sharp folds from the stencil."""
    centers, normals = pm.f_center, pm.f_normal
    values = np.zeros((len(pm.f), 2))
    tangent = np.zeros_like(normals)
    confidence = np.zeros(len(pm.f))
    reliable = np.zeros(len(pm.f), dtype=bool)
    sharp_cosine = np.cos(np.deg2rad(35))
    # Keep the scalar norm and per-face column layout used by the solver.
    # Batch only the independent cross products, avoiding tiny-array dispatch.
    axes = np.eye(3)[np.argmin(abs(normals), axis=1)]
    u = np.cross(normals, axes)
    lengths = np.asarray([np.linalg.norm(vector) for vector in u])
    valid_basis = lengths != 0
    np.divide(u, lengths[:, None], out=u, where=valid_basis[:, None])
    bases = np.stack((u, np.cross(normals, u)), axis=1).transpose(0, 2, 1)
    for fid in range(len(pm.f)):
        near = {fid}
        for _ in range(2):
            near |= {n for face in list(near) for n in adjacency[face]
                     if normals[n] @ normals[fid] > sharp_cosine}
        near.discard(fid)
        if len(near) < 3:
            continue
        n = normals[fid]
        if not valid_basis[fid]:
            continue
        basis = bases[fid]
        ids = sorted(near)
        x = (centers[ids] - centers[fid]) @ basis
        y = (normals[ids] - n) @ basis
        matrix, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-6)
        if rank < 2:
            continue
        eigen, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
        reliable[fid] = True
        values[fid] = eigen
        direction = int(np.argmin(abs(eigen)))
        tangent[fid] = basis @ vectors[:, direction]
        confidence[fid] = abs(eigen[1]-eigen[0]) / max(np.linalg.norm(eigen), 1e-12)
    return values, tangent, np.minimum(confidence, 1.), reliable


def _data(pm, node, ids, h):
    kind, params = node['type'], node['params']
    points = pm.v[pm.f[ids]].reshape(-1, 3)
    if kind not in SURFACE_METHODS:
        faces = np.asarray(node['f'], dtype=int)
        normal = (pm.f_normal[faces] * pm.f_area[faces, None]).sum(0)
        if np.linalg.norm(normal) < 1e-12:
            normal = pm.f_normal[faces[np.argmax(pm.f_area[faces])]].copy()
        normal /= max(np.linalg.norm(normal), 1e-300)
        center = np.average(pm.f_center[faces], axis=0, weights=pm.f_area[faces])
        kind, params = 'Plane', np.r_[normal, -normal @ center]
    if kind == 'SplineExtrusion':
        distance = surface_residuals(params, points)[0]
    elif kind == 'Plane':
        distance = abs(points @ params[:3] + params[3])
    elif kind == 'Sphere':
        distance = abs(np.linalg.norm(points-params[:3], axis=1)-params[3])
    else:
        q = points-params[:3]
        z = q @ params[3:6]
        rho = np.linalg.norm(q-np.outer(z, params[3:6]), axis=1)
        if kind == 'Cylinder':
            distance = abs(rho-params[6])
        elif kind == 'Cone':
            distance = abs(rho*np.cos(params[6])-z*np.sin(params[6]))
            distance[z < 0] += abs(z[z < 0])
        else:
            distance = abs(np.hypot(rho-params[6], z)-params[7])
    predicted = SurfaceFitter.normals_at(kind, params, pm.f_center[ids])
    predicted = predicted / np.maximum(np.linalg.norm(predicted, axis=1)[:, None], 1e-300)
    angle = 1-abs(np.einsum('ij,ij->i', predicted, pm.f_normal[ids]))
    return np.minimum((distance.reshape(-1, 3)**2).mean(1)/(h*h) + angle/.06, 25.)


def _simple_transfer(pm, labels, face, target, adjacency, allowed, protected):
    """Move a boundary triangle without changing either region's topology.

    Each side must share one/two edges; vertex links must remain a single fan.
    This excludes isolated islands, neck removal, hole filling and pinches.
    """
    source = labels[face]
    neighbors = adjacency[face]
    if (any(allowed[n] and labels[n] not in (source, target) for n in neighbors) or
            any(sum(labels[n] == p for n in neighbors) not in (1, 2) for p in (source, target))):
        return False
    if any((source != labels[n]) != (target != labels[n])
           for n in protected[face]):
        return False
    for vertex in pm.f[face]:
        incident = pm._vertex_faces[int(vertex)]
        # A junction with a fixed exterior cap is a boundary endpoint, not a
        # three-region junction inside the VSA domain. It may slide along the
        # unchanged cap/feature edge as the endpoint is corrected.
        before = {labels[f] for f in incident if allowed[f]}
        after = {target if f == face else labels[f] for f in incident if allowed[f]}
        if len(after) > 2 and after != before:
            return False
        for p in (source, target):
            link = defaultdict(set)
            for fid in incident:
                if (target if fid == face else labels[fid]) != p:
                    continue
                a, b = (int(v) for v in pm.f[fid] if v != vertex)
                link[a].add(b)
                link[b].add(a)
            if not link:
                continue
            seen, pending = set(), [next(iter(link))]
            while pending:
                v = pending.pop()
                if v not in seen:
                    seen.add(v)
                    pending.extend(link[v]-seen)
            if len(seen) != len(link) or any(len(n) > 2 for n in link.values()):
                return False
    return True


def _is_g1_pair(models, first, second, points, angle_degrees):
    """Recognize an analytic G1 seam from fitted normals, independent of GT."""
    first_model, second_model = models[first], models[second]
    if (not len(points) or first_model['type'] not in ANALYTIC_METHODS
            or second_model['type'] not in ANALYTIC_METHODS):
        return False
    first_normals = np.array(SurfaceFitter.normals_at(
        first_model['type'], first_model['params'], points), copy=True)
    second_normals = np.array(SurfaceFitter.normals_at(
        second_model['type'], second_model['params'], points), copy=True)
    first_normals /= np.maximum(np.linalg.norm(first_normals, axis=1)[:, None], 1e-300)
    second_normals /= np.maximum(np.linalg.norm(second_normals, axis=1)[:, None], 1e-300)
    alignment = np.clip(abs(np.einsum('ij,ij->i', first_normals, second_normals)), 0., 1.)
    angles = np.degrees(np.arccos(alignment))
    return bool(np.percentile(angles, 90) <= angle_degrees)


def _seam_quality(pm, first, second):
    """Return mesh-chain size and local turning for one patch interface."""
    neighbors = defaultdict(list)
    edges = pm.graph.edges[first, second].get('mesh_edges', ())
    for a, b in edges:
        neighbors[int(a)].append(int(b))
        neighbors[int(b)].append(int(a))
    turns = []
    for vertex, adjacent in neighbors.items():
        if len(adjacent) != 2:
            continue
        first_direction = pm.v[adjacent[0]]-pm.v[vertex]
        second_direction = pm.v[adjacent[1]]-pm.v[vertex]
        first_direction /= max(np.linalg.norm(first_direction), 1e-300)
        second_direction /= max(np.linalg.norm(second_direction), 1e-300)
        turns.append(np.degrees(np.arccos(np.clip(
            -first_direction @ second_direction, -1., 1.
        ))))
    return dict(
        vertices=len(neighbors),
        branches=sum(len(adjacent) > 2 for adjacent in neighbors.values()),
        endpoints=sum(len(adjacent) == 1 for adjacent in neighbors.values()),
        p95=float(np.percentile(turns, 95)) if turns else 0.,
    )


@timed('boundary.regularize')
def merge_jagged_g1_components(border_type, *, fit_threshold=.95,
                               turn_degrees=20., min_vertices=20, min_seams=2):
    """Replace unsupported analytic seam networks with one smooth extrusion.

    A face-label boundary is retained only when it already follows a plausible
    mesh chain.  Connected networks of several long, flat G1 interfaces with
    large alternating turns are VSA decomposition artifacts, not geometric
    model edges.  They may be removed only when one spline extrusion explains
    both their union and every original patch at the terminal fit threshold.
    """
    if not 0 < fit_threshold < 1:
        raise ValueError('fit_threshold must lie between 0 and 1')
    pm = border_type.patch_mesh
    models = {patch: dict(node) for patch, node in pm.graph.nodes(data=True)}
    candidates = nx.Graph()
    qualities = {}
    for first, second, edge in pm.graph.edges(data=True):
        if (edge.get('border_type') != 3
                or models[first].get('type') not in ANALYTIC_METHODS
                or models[second].get('type') not in ANALYTIC_METHODS):
            continue
        quality = _seam_quality(pm, first, second)
        if (quality['vertices'] < min_vertices or quality['branches']
                or quality['endpoints'] not in (0, 2)
                or quality['p95'] <= turn_degrees):
            continue
        points = np.asarray([
            (pm.v[a]+pm.v[b])*.5 for a, b in edge.get('mesh_edges', ())
        ]).reshape(-1, 3)
        if not _is_g1_pair(models, first, second, points, 15.):
            continue
        candidates.add_edge(first, second)
        qualities[tuple(sorted((first, second)))] = quality
    stats = dict(candidate_seams=len(qualities), attempted_components=0,
                 merged_components=0, merged_patches=0)
    components = [component for component in nx.connected_components(candidates)
                  if candidates.subgraph(component).number_of_edges() >= min_seams]
    if not components:
        border_type.boundary_regularization_stats = stats
        return stats
    fitting = border_type._get_surface_fitter()
    for component in components:
        component = set(component)
        internal = [(first, second, edge) for first, second, edge in pm.graph.edges(data=True)
                    if first in component and second in component]
        if any(
            edge.get('border_type') != 3 or not _is_g1_pair(
                models, first, second,
                np.asarray([(pm.v[a]+pm.v[b])*.5
                            for a, b in edge.get('mesh_edges', ())]).reshape(-1, 3),
                15.,
            )
            for first, second, edge in internal
        ):
            continue
        stats['attempted_components'] += 1
        faces = np.sort(np.concatenate([
            np.asarray(pm.patch2f[patch], dtype=int) for patch in component
        ]))
        result = fitting.fit_spline(faces)
        if (result.get('type') != 'SplineExtrusion'
                or result.get('fit_rate', 0.) <= fit_threshold
                or any(fitting.score('SplineExtrusion', result['params'], pm.patch2f[patch])
                       <= fit_threshold for patch in component)):
            continue
        keep = min(component)
        patches = {patch: list(face_ids) for patch, face_ids in pm.patch2f.items()
                   if patch not in component}
        patches[keep] = faces.tolist()
        retained = {
            patch: {
                key: copy.deepcopy(node[key])
                for key in ('type', 'params', 'fit_rate') if key in node
            }
            for patch, node in models.items() if patch not in component
        }
        pm.set_partition(patches)
        pm.construct_graph()
        for patch, node in pm.graph.nodes(data=True):
            if patch == keep:
                node.update(copy.deepcopy(result))
                node['refined_version'] = node['version']
            else:
                node.update(retained[patch])
            node['fitted_version'] = node['version']
        stats['merged_components'] += 1
        stats['merged_patches'] += len(component)
        models = {patch: dict(node) for patch, node in pm.graph.nodes(data=True)}
    if stats['merged_components']:
        border_type.get_all_borders()
    border_type.boundary_regularization_stats = stats
    return stats


@timed('boundary.geometry')
def _boundary_geometry(pm, allowed):
    """Label-independent mesh links and protected sharp-edge neighborhoods."""
    adjacency, protected = defaultdict(set), defaultdict(set)
    links, lengths = [], []
    frozen = ~allowed
    sharp_threshold = np.cos(np.deg2rad(35))
    for edge, owners in pm._edge_faces.items():
        if len(owners) > 2:
            frozen[owners] = True
            continue
        if len(owners) == 1:
            continue
        a, b = owners
        adjacency[a].add(b)
        adjacency[b].add(a)
        length = np.linalg.norm(pm.v[edge[0]]-pm.v[edge[1]])
        lengths.append(length)
        links.append((a, b, edge, length))
        if pm.f_normal[a] @ pm.f_normal[b] < sharp_threshold:
            protected[a].add(b)
            protected[b].add(a)
            if allowed[a] == allowed[b]:
                frozen[[a, b]] = True
    return adjacency, links, lengths, frozen, protected

@timed('boundary.optimize')
def optimize_boundaries(border_type, allowed_faces, band_rings=3, length_weight=.35,
                        g1_length_weight=.5, g1_angle_degrees=10., max_passes=2,
                        *, max_model_passes=3):
    """Alternate label optimization and support refitting until labels stabilize.

    A refit can change the surface family (e.g. Cylinder to Plane). Rebuild
    the curvature evidence and cut costs for that support before finishing.
    Each round retains the fixed-support energy and topology guards below;
    energy_gain sums those within-round improvements across different models.
    """
    if not isinstance(max_model_passes, (int, np.integer)) or max_model_passes < 1:
        raise ValueError('max_model_passes must be a positive integer')
    allowed_faces = tuple(allowed_faces)
    totals, g1_pairs = None, set()
    geometry_cache = {}
    counters = ('attempts', 'accepted', 'moved_faces', 'rejected_topology',
                'topology_projected', 'rejected_fit', 'energy_gain')
    for model_pass in range(max_model_passes):
        stats = _optimize_boundaries_once(
            border_type, allowed_faces, band_rings, length_weight,
            g1_length_weight, g1_angle_degrees, max_passes,
            geometry_cache=geometry_cache,
        )
        g1_pairs.update(stats.pop('_g1_pairs', ()))
        if totals is None:
            totals = dict(stats)
        else:
            for key in counters:
                totals[key] += stats[key]
            totals['boundary_length_after'] = stats['boundary_length_after']
            if 'supported_planar_faces' in stats:
                totals['supported_planar_faces'] = stats['supported_planar_faces']
        totals['g1_pairs'] = len(g1_pairs)
        totals['model_passes'] = model_pass + 1
        if not stats['accepted']:
            break
    return totals


@timed('boundary.labels')
def _optimize_boundaries_once(border_type, allowed_faces, band_rings, length_weight,
                               g1_length_weight, g1_angle_degrees, max_passes,
                               *, geometry_cache):
    """Fixed-support binary cuts; accept only improving, topology-safe partitions.

    Vertices, triangles, patch IDs/count and non-VSA labels stay fixed.
    Interior VSA junctions and sharp features are protected. Label endpoints
    may slide along an open boundary or a feature against a fixed exterior
    patch. Analytic seams whose fitted normals satisfy G1 continuity receive
    stronger label-boundary regularization. No geometry smoothing is done.
    """
    pm = border_type.patch_mesh
    labels = pm.f2patch.copy()
    allowed = np.zeros(len(pm.f), dtype=bool)
    allowed[np.asarray(list(allowed_faces), dtype=int)] = True
    if 'mesh' not in geometry_cache:
        geometry_cache['mesh'] = _boundary_geometry(pm, allowed)
    adjacency, links, lengths, base_frozen, protected = geometry_cache['mesh']
    frozen = base_frozen.copy()
    vertex_labels = defaultdict(set)
    for fid, tri in enumerate(pm.f):
        for v in tri:
            if allowed[fid]:
                vertex_labels[int(v)].add(int(labels[fid]))
    for vertex, owners in vertex_labels.items():
        if len(owners) > 2:
            frozen[list(pm._vertex_faces[vertex])] = True
    stats = dict(attempts=0, accepted=0, moved_faces=0, rejected_topology=0, topology_projected=0,
                 rejected_fit=0, energy_gain=0., boundary_length_before=0., boundary_length_after=0.,
                 g1_pairs=0)
    if not links or not allowed.any() or not np.any(pm.f_area > 0):
        return stats
    if 'normalization' not in geometry_cache:
        h = max(float(np.median(lengths)), np.finfo(float).tiny)
        area = pm.f_area / max(float(np.median(pm.f_area[pm.f_area > 0])), np.finfo(float).tiny)
        directions = [(pm.v[edge[1]]-pm.v[edge[0]]) / max(length, 1e-300)
                      for _, _, edge, length in links]
        geometry_cache['normalization'] = h, area, directions
    h, area, directions = geometry_cache['normalization']
    models = {p: dict(node) for p, node in pm.graph.nodes(data=True)}
    # Geometry is fixed throughout the alternating label/model rounds. Keep
    # the raw estimate and copy it before label-dependent planar calibration.
    if 'curvature' not in geometry_cache:
        geometry_cache['curvature'] = _curvature(pm, adjacency)
    curvature, tangent, confidence, reliable = (
        values.copy() for values in geometry_cache['curvature']
    )
    # A stencil spanning a plane/curve seam imports the curved neighbors'
    # normal variation into genuinely planar faces. A known plane supplies a
    # stronger local certificate: all three vertices lie on it and the face
    # normal agrees. Recover the dominant mesh plane first, since a VSA fit
    # contaminated by curved triangles may slightly tilt/offset its support.
    # Apply this to both labels, so misplaced planar triangles can return.
    if 'allowed_points' not in geometry_cache:
        ids = np.flatnonzero(allowed)
        geometry_cache['allowed_points'] = ids, pm.v[pm.f[ids]]
    ids, points = geometry_cache['allowed_points']
    planar = np.zeros(len(pm.f), dtype=bool)
    for p, node in models.items():
        if node['type'] != 'Plane' or not np.any(allowed & (labels == p)):
            continue
        params = node['params']
        size = np.linalg.norm(params[:3])
        if size == 0:
            continue
        fitted_normal = params[:3]/size
        owned = np.flatnonzero(allowed & (labels == p))
        alignment = abs(pm.f_normal[owned] @ fitted_normal)
        seed = owned[np.argmax(alignment)]
        if alignment.max() < 1-1e-4 or abs(pm.f_center[seed] @ fitted_normal+params[3]/size) > .1*h:
            continue
        normal = pm.f_normal[seed]
        offset = -normal @ pm.f_center[seed]
        distance = np.max(abs(points @ normal+offset), axis=1)
        aligned = abs(pm.f_normal[ids] @ normal) >= 1-1e-8
        supported = ids[(distance <= 1e-6*h) & aligned]
        consensus = supported[labels[supported] == p]
        if len(consensus) >= 3 and pm.f_area[consensus].sum() > .5*pm.f_area[owned].sum():
            planar[supported] = True
    curvature[planar] = 0.
    tangent[planar] = 0.
    confidence[planar] = 0.
    reliable[planar] = True
    stats['supported_planar_faces'] = int(planar.sum())
    kscale = max(float(np.percentile(np.linalg.norm(curvature, axis=1), 90))*.25, 1e-6/h)
    weighted = []
    for (a, b, edge, length), direction in zip(links, directions):
        jump = np.linalg.norm(curvature[a]-curvature[b])
        feature = .1 + .9*np.exp(-.5*(jump/kscale)**2)
        alignment = max(abs(direction @ tangent[a]), abs(direction @ tangent[b]))
        directional = 1+.5*min(confidence[a], confidence[b])*(1-alignment**2)
        weighted.append((a, b, length/h*feature*directional))
    if 'incident_links' not in geometry_cache:
        incident_links = [[] for _ in pm.f]
        for index, (a, b, _, _) in enumerate(links):
            incident_links[a].append(index)
            incident_links[b].append(index)
        geometry_cache['incident_links'] = incident_links
    incident_links = geometry_cache['incident_links']

    def link_pair(state, index):
        a, b, _ = weighted[index]
        first, second = int(state[a]), int(state[b])
        if first != second:
            return (min(first, second), max(first, second))
        return None

    by_pair = defaultdict(set)
    for index in range(len(weighted)):
        pair = link_pair(labels, index)
        if pair is not None:
            by_pair[pair].add(index)

    def boundary_length(state):
        return sum(length for a, b, _, length in links if state[a] != state[b])
    stats['boundary_length_before'] = boundary_length(labels)
    g1_pairs = set()
    def curvature_data(node, ids):
        # A tangent plane can beat an imperfect cylinder fit in positional
        # residual alone. Preserve the observed curved band at a G1 seam by
        # also comparing its normal variation with analytic curvature.
        kind, params = node['type'], node['params']
        expected = np.zeros((len(ids), 2))
        if kind == 'Cylinder':
            expected[:, 1] = 1/max(abs(params[6]), 1e-300)
        elif kind == 'Sphere':
            expected[:] = 1/max(abs(params[3]), 1e-300)
        elif kind in ('Cone', 'Torus'):
            q = pm.f_center[ids]-params[:3]
            z = q @ params[3:6]
            rho = np.maximum(np.linalg.norm(q-np.outer(z, params[3:6]), axis=1), 1e-300)
            if kind == 'Cone':
                expected[:, 1] = abs(np.cos(params[6]))/rho
            else:
                expected[:, 0] = 1/max(abs(params[7]), 1e-300)
                expected[:, 1] = abs((rho-params[6])/max(abs(params[7]), 1e-300)/rho)
        expected.sort(axis=1)
        observed = np.sort(abs(curvature[ids]), axis=1)
        normalization = np.maximum(np.maximum(np.linalg.norm(observed, axis=1),
                                   np.linalg.norm(expected, axis=1))*.25, kscale) + 1e-6/h
        error = np.sum((observed-expected)**2, axis=1)/normalization**2
        return np.minimum(error, 25.)*reliable[ids]
    # Every accepted transfer preserves the signature for both regions.
    # Keep the initial signature when another cut visits either region.
    topology = {}
    for _ in range(max_passes):
        pairs = sorted(pair for pair, indices in by_pair.items()
                       if any(allowed[links[i][0]] and allowed[links[i][1]] for i in indices))
        for first, second in pairs:
            pair_links = [links[i] for i in sorted(by_pair.get((first, second), ()))]
            points = np.asarray([(pm.v[edge[0]]+pm.v[edge[1]])*.5
                                 for _, _, edge, _ in pair_links]).reshape(-1, 3)
            g1_pair = _is_g1_pair(models, first, second, points, g1_angle_degrees)
            if g1_pair:
                g1_pairs.add((first, second))
            smoothness = max(length_weight, g1_length_weight) if g1_pair else length_weight
            seeds = {face for a, b, _, _ in pair_links for face in (a, b)}
            band = set(seeds)
            for _ in range(band_rings):
                band |= {n for face in list(band) for n in adjacency[face]
                         if labels[n] in (first, second)}
            free = sorted(face for face in band if not frozen[face])
            if not free:
                continue
            # Keep an interior anchor for each region even on very small meshes.
            free_set = set(free)
            for p in (first, second):
                core = np.flatnonzero(labels == p)
                if all(fid in free_set for fid in core):
                    anchor = int(core[np.argmax(pm.f_area[core])])
                    free.remove(anchor)
                    free_set.remove(anchor)
            if not free:
                continue
            stats['attempts'] += 1
            ids = np.asarray(free)
            d0 = area[ids]*(_data(pm, models[first], ids, h)+curvature_data(models[first], ids))
            d1 = area[ids]*(_data(pm, models[second], ids, h)+curvature_data(models[second], ids))
            graph = nx.DiGraph()
            source, sink = 'source', 'sink'
            graph.add_nodes_from([source, sink, *free])
            slots = {fid: i for i, fid in enumerate(free)}
            relevant_links = sorted({i for fid in free for i in incident_links[fid]})
            relevant = [(a, b, (smoothness if labels[a] in (first, second)
                                and labels[b] in (first, second) else length_weight)*w)
                        for a, b, w in (weighted[i] for i in relevant_links)]
            for a, b, w in relevant:
                if a in slots and b in slots:
                    graph.add_edge(a, b, capacity=w)
                    graph.add_edge(b, a, capacity=w)
                else:
                    variable, fixed = (a, b) if a in slots else (b, a)
                    d0[slots[variable]] += w*(labels[fixed] != first)
                    d1[slots[variable]] += w*(labels[fixed] != second)
            for fid, x, y in zip(free, d0, d1):
                graph.add_edge(source, fid, capacity=float(y))
                graph.add_edge(fid, sink, capacity=float(x))
            _, (left, _) = nx.minimum_cut(graph, source, sink)
            candidate = labels.copy()
            candidate[ids] = [first if fid in left else second for fid in free]
            old_energy = float(np.where(labels[ids] == first, d0, d1).sum())
            new_energy = float(np.where(candidate[ids] == first, d0, d1).sum())
            # d0/d1 already include fixed-neighbor edges; add only free/free.
            for a, b, w in relevant:
                if a in slots and b in slots:
                    old_energy += w*(labels[a] != labels[b])
                    new_energy += w*(candidate[a] != candidate[b])
            if new_energy >= old_energy-1e-9 or np.array_equal(candidate, labels):
                continue
            for patch in (first, second):
                if patch not in topology:
                    topology[patch] = signature(pm.f, np.flatnonzero(labels == patch))
            def valid_topology(
                state, *, first=first, second=second,
                baseline=labels,
            ):
                if any(topology[p] != signature(pm.f, np.flatnonzero(state == p))
                       for p in (first, second)):
                    return False
                changed = np.flatnonzero(state != baseline)
                removed, added = defaultdict(set), set()
                for index in {i for fid in changed for i in incident_links[fid]}:
                    old_pair, new_pair = link_pair(baseline, index), link_pair(state, index)
                    if old_pair == new_pair:
                        continue
                    if new_pair is not None:
                        if new_pair not in by_pair:
                            return False
                        added.add(new_pair)
                    if old_pair is not None:
                        removed[old_pair].add(index)
                if any(pair not in added and indices == by_pair[pair] for pair, indices in removed.items()):
                    return False
                if any((baseline[a] != baseline[b]) != (state[a] != state[b])
                       for a in changed for b in protected.get(a, ())):
                    return False
                for vertex in np.unique(pm.f[changed]):
                    incident = pm._vertex_faces[int(vertex)]
                    movable = [f for f in incident if allowed[f]]
                    after = set(state[movable])
                    if len(after) > 2 and after != set(baseline[movable]):
                        return False
                return True
            if not valid_topology(candidate):
                # Frozen endpoints can make an unconstrained min-cut detach a
                # sliver. Project toward it with simple boundary-face moves,
                # then recheck the SAME complete-region energy and topology.
                stats['topology_projected'] += 1
                projected = labels.copy()
                remaining = set(int(fid) for fid in ids if candidate[fid] != labels[fid])
                pair_neighbors = defaultdict(list)
                for a, b, w in relevant:
                    if a in slots and b in slots:
                        pair_neighbors[a].append((b, w))
                        pair_neighbors[b].append((a, w))
                def delta(
                    fid, *, slots=slots, target_state=candidate, d0=d0, d1=d1,
                    first=first, projected=projected, pair_neighbors=pair_neighbors,
                ):
                    i = slots[fid]
                    target = target_state[fid]
                    return ((d0[i] if target == first else d1[i]) -
                            (d0[i] if projected[fid] == first else d1[i]) +
                            sum(w*(int(target != projected[n])-int(projected[fid] != projected[n]))
                                for n, w in pair_neighbors[fid]))
                while remaining:
                    moved = []
                    for fid in sorted(remaining, key=lambda fid: (delta(fid), fid)):
                        if _simple_transfer(pm, projected, fid, candidate[fid], adjacency, allowed, protected):
                            projected[fid] = candidate[fid]
                            moved.append(fid)
                    if not moved:
                        break
                    remaining.difference_update(moved)
                candidate = projected
                new_energy = float(np.where(candidate[ids] == first, d0, d1).sum())
                new_energy += sum(w*(candidate[a] != candidate[b]) for a, b, w in relevant
                                  if a in slots and b in slots)
                if not valid_topology(candidate):
                    stats['rejected_topology'] += 1
                    continue
                if new_energy >= old_energy-1e-9 or np.array_equal(candidate, labels):
                    continue
            fitting = border_type._get_surface_fitter()
            if any(models[p]['type'] in SURFACE_METHODS and
                   fitting.score(models[p]['type'], models[p]['params'], np.flatnonzero(candidate == p)) <= .9
                   for p in (first, second)):
                stats['rejected_fit'] += 1
                continue
            changed = np.flatnonzero(candidate != labels)
            for index in {i for fid in changed for i in incident_links[fid]}:
                old_pair, new_pair = link_pair(labels, index), link_pair(candidate, index)
                if old_pair == new_pair:
                    continue
                if old_pair is not None:
                    by_pair[old_pair].remove(index)
                    if not by_pair[old_pair]:
                        del by_pair[old_pair]
                if new_pair is not None:
                    by_pair[new_pair].add(index)
            stats['moved_faces'] += len(changed)
            stats['accepted'] += 1
            stats['energy_gain'] += old_energy-new_energy
            labels = candidate
    stats['boundary_length_after'] = boundary_length(labels)
    stats['g1_pairs'] = len(g1_pairs)
    stats['_g1_pairs'] = g1_pairs
    if stats['accepted']:
        patches = {p: np.flatnonzero(labels == p).tolist() for p in models}
        pm.set_partition(patches)
        pm.construct_graph()
        for p, node in pm.graph.nodes(data=True):
            if patches[p] == models[p]['f']:
                node.update(models[p])
            else:
                node.update(border_type._get_surface_fitter().fit(np.asarray(patches[p]),
                            preferred=(models[p]['type'],),
                            allow_spline=models[p]['type'] == 'SplineExtrusion'))
            node['fitted_version'] = node['version']
        border_type.get_all_borders()
    return stats
