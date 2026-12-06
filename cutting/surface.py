"""Reference-surface intersection graphs and shortest separating return paths.

Intersection curves are polygonal approximations on the ORIGINAL triangles.
No cap is generated. A return path is accepted only if its union with the
guide is a simple closed cycle that separates the refined face adjacency.
"""
from utils.seg_timing import timed

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from primitive_fitting.parameters import named_parameters, parameters_valid
from primitive_fitting.spline_extrusion import surface_residuals, prepare_spline_profile


class SurfaceCutError(ValueError):
    """A failed, non-destructive surface cut with a machine-readable reason."""
    def __init__(self, reason, message):
        self.reason = reason
        super().__init__(f'[Surface Cut: {reason}] {message}')


class ReferenceSurface:
    TYPES = {'Plane', 'Cylinder', 'Sphere', 'Cone', 'Torus', 'SplineExtrusion'}

    def __init__(self, kind, parameters):
        if kind not in self.TYPES:
            raise SurfaceCutError('unsupported_surface', str(kind))
        self.kind = kind
        try:
            self.params = named_parameters(kind, parameters)
        except (KeyError, ValueError, TypeError) as error:
            raise SurfaceCutError('invalid_surface', 'Incomplete reference parameters') from error
        p = self.params
        if not parameters_valid(p):
            raise SurfaceCutError('invalid_surface', 'Non-finite reference parameters')
        direction = p.get('normal', p.get('axis'))
        if direction is not None and np.linalg.norm(direction) <= 1e-15:
            raise SurfaceCutError('invalid_surface', 'Zero reference direction')
        if any(p.get(name, 1.) <= 0 for name in ('radius', 'major_radius', 'minor_radius')):
            raise SurfaceCutError('invalid_surface', 'Reference radii must be positive')
        if kind == 'Cone' and not 0 < p['half_angle'] < np.pi/2:
            raise SurfaceCutError('invalid_surface', 'Cone half angle must lie between 0 and pi/2')
        try:
            self.profile = prepare_spline_profile(p) if kind == 'SplineExtrusion' else None
        except (KeyError, ValueError, TypeError) as error:
            raise SurfaceCutError('invalid_surface', 'Incomplete spline reference') from error

    def values(self, points):
        return self._evaluator()(np.asarray(points, dtype=float).reshape(-1, 3))

    def _evaluator(self):
        """Freeze field constants for one intersection search."""
        p, kind = self.params, self.kind
        if kind == 'Plane':
            normal, offset = p['normal'], p['offset']
            length = np.linalg.norm(normal)
            return lambda x: (x @ normal + offset) / length
        if kind == 'Sphere':
            center, radius = p['center'], p['radius']
            return lambda x: np.linalg.norm(x-center, axis=1) - radius
        if kind == 'SplineExtrusion':
            return lambda x: surface_residuals(p, x, signed=True, _profile=self.profile)[0]
        origin = p['apex'] if kind == 'Cone' else p.get('axis_point', p.get('center'))
        axis = p['axis'] / np.linalg.norm(p['axis'])

        def coordinates(x):
            q = x - origin
            z = q @ axis
            return np.linalg.norm(q-z[:, None]*axis, axis=1), z

        if kind == 'Cylinder':
            radius = p['radius']
            return lambda x: coordinates(x)[0] - radius
        if kind == 'Cone':
            cosine, sine = np.cos(p['half_angle']), np.sin(p['half_angle'])

            def cone(x):
                rho, z = coordinates(x)
                return rho*cosine - z*sine

            return cone
        major, minor = p['major_radius'], p['minor_radius']

        def torus(x):
            rho, z = coordinates(x)
            return np.hypot(rho-major, z) - minor

        return torus

    def excludes_zero(self, triangles, tolerance):
        """Conservatively exclude a zero using interval bounds on analytic fields."""
        p, kind = self.params, self.kind
        origin = p['apex'] if kind == 'Cone' else p.get('axis_point', p.get('center'))
        local = np.asarray(triangles, dtype=float) - origin
        if kind == 'Sphere':
            radial = local
        else:
            axis = p['axis'] / np.linalg.norm(p['axis'])
            axial = local @ axis
            radial = local - axial[:, :, None] * axis
        center = radial.mean(axis=1)
        norm = np.linalg.norm(center, axis=1)
        direction = np.divide(center, norm[:, None], out=np.zeros_like(center), where=norm[:, None] > 0)
        tangent = np.einsum('ijk,ik->ij', radial, direction)
        if kind == 'Cone':
            lower = np.min(np.cos(p['half_angle'])*tangent - np.sin(p['half_angle'])*axial, axis=1)
            threshold = tolerance
        elif kind == 'Torus':
            radial_lower = np.maximum(0., tangent.min(axis=1))
            radial_upper = np.linalg.norm(radial, axis=2).max(axis=1)
            axial_lower, axial_upper = axial.min(axis=1), axial.max(axis=1)
            radial_gap = np.maximum(0., np.maximum(radial_lower-p['major_radius'], p['major_radius']-radial_upper))
            axial_gap = np.maximum(0., np.maximum(axial_lower, -axial_upper))
            lower = np.hypot(radial_gap, axial_gap)
            threshold = p['minor_radius'] + tolerance
            # The whole (rho, z) rectangle must fit inside the tube to
            # exclude interior cells. Vertex signs alone miss the inner rim.
            radial_max = np.maximum(abs(radial_lower-p['major_radius']), abs(radial_upper-p['major_radius']))
            axial_max = np.maximum(abs(axial_lower), abs(axial_upper))
            upper = np.hypot(radial_max, axial_max)
        else:
            lower = tangent.min(axis=1)
            threshold = p['radius'] + tolerance
        roundoff = 64*np.finfo(float).eps * (np.max(abs(local), axis=(1, 2)) + abs(threshold))
        exterior = lower > threshold + roundoff
        if kind == 'Torus':
            return exterior | (upper < p['minor_radius'] - tolerance - roundoff)
        return exterior


class _FacePartition:
    """Immutable adjacency reused for all path trials on one triangulation."""

    def __init__(self, faces):
        self.size = len(faces)
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        ordered = edges[order]
        shared = np.all(ordered[:-1] == ordered[1:], axis=1)
        if np.any(shared[:-1] & shared[1:]):
            raise SurfaceCutError('non_manifold_result', 'An edge has more than two incident faces')
        shared = np.flatnonzero(shared)
        self.edge_ids = {tuple(edge): i for i, edge in enumerate(ordered[shared])}
        self.first = order[shared] // 3
        self.second = order[shared + 1] // 3

    def separate(self, cuts, required_cuts):
        required = [self.edge_ids[edge] for edge in required_cuts if edge in self.edge_ids]
        cut = [self.edge_ids[edge] for edge in cuts if edge in self.edge_ids]
        if not required or not cut:
            return None
        active = np.ones(len(self.first), dtype=bool)
        active[cut] = False
        left, right = self.first[active], self.second[active]
        graph = coo_matrix((np.ones(len(left), dtype=np.uint8), (left, right)),
                           shape=(self.size, self.size)).tocsr()
        count, labels = connected_components(graph, directed=False)
        if (count < 2 or np.any(labels[self.first[required]] == labels[self.second[required]])
                or not np.any(labels[self.first[cut]] != labels[self.second[cut]])):
            return None
        order = np.argsort(labels, kind='stable')
        groups = np.split(order, np.cumsum(np.bincount(labels, minlength=count))[:-1])
        return sorted(groups, key=lambda ids: ids[0])


@timed('cut.separate')
def split_face_components(vertices, faces, source_faces, pm, cuts, required_cuts=(), *, partition=None):
    """Shared topology partition: cut edges, retain source patch ownership."""
    faces = np.asarray(faces, dtype=int)
    if partition is None:
        partition = _FacePartition(faces)
    components = partition.separate(cuts, required_cuts)
    if components is None:
        return None
    source_faces = np.asarray(source_faces, dtype=int)
    objects = []
    for ids in components:
        selected = faces[ids]
        used, inverse = np.unique(selected, return_inverse=True)
        patches = defaultdict(list)
        sources = source_faces[ids]
        for local, patch in enumerate(pm.f2patch[sources]):
            patches[int(patch)].append(local)
        objects.append(dict(v=vertices[used].copy(), f=inverse.reshape(-1, 3),
                            patch=list(patches.values()),
                            source_faces=sources.copy()))
    return objects


@dataclass
class _PreparedIntersection:
    vertices: list
    graph: nx.Graph
    segments: dict
    boundary: dict
    stats: dict
    refined: tuple = None
    partition: _FacePartition = None

    def triangulate(self, cutter):
        if self.refined is None:
            self.refined = cutter._triangulate(self.vertices, self.segments, self.boundary)
            self.partition = _FacePartition(self.refined[0])
        return self.refined


class SurfaceTracingCut:
    """Build intersections once; enumerate shortest simple return paths.

    max_depth bounds intersection approximation; max_paths bounds alternative
    topology attempts. Exhausting either search does not prove no exact
    analytic solution exists. max_paths=None allows exhaustive finite paths.
    """
    def __init__(self, patch_mesh, *, verbose=True, tolerance=None,
                 curve_tolerance=None, max_depth=7, max_paths=32):
        self.pm, self.verbose = patch_mesh, verbose
        v = np.asarray(patch_mesh.v)
        scale = float(np.linalg.norm(np.ptp(v, axis=0)))
        self.tolerance = max(1e-7*scale, 100*np.finfo(float).eps*np.max(abs(v))) if tolerance is None else float(tolerance)
        self.curve_tolerance = max(self.tolerance*10, 2e-4*scale) if curve_tolerance is None else float(curve_tolerance)
        if self.tolerance <= 0 or self.curve_tolerance <= 0 or max_depth < 0:
            raise ValueError('Surface-cut tolerances must be positive and depth nonnegative')
        if max_paths is not None and max_paths < 1:
            raise ValueError('max_paths must be positive or None')
        self.max_depth, self.max_paths = max_depth, max_paths
        self.stats = {}

    @staticmethod
    def _intersection_key(surface, reference_p_ids):
        if surface.kind == 'SplineExtrusion':
            return None
        if surface.kind == 'PlaneEnvelope':
            parameters = surface.normals.tobytes(), surface.offsets.tobytes()
        else:
            parameters = (np.asarray(surface.params, dtype=float).tobytes(),)
        return surface.kind, tuple(reference_p_ids), parameters

    def _prepare_intersection(self, surface, reference_p_ids, cache):
        key = self._intersection_key(surface, reference_p_ids) if cache is not None else None
        prepared = cache.get(key) if key is not None else None
        reused = prepared is not None
        if prepared is None:
            vertices, graph, segments, boundary = self._intersection_graph(surface, reference_p_ids)
            prepared = _PreparedIntersection(vertices, graph, segments, boundary, dict(self.stats))
            if key is not None:
                if len(cache) >= 4:
                    del cache[next(iter(cache))]
                cache[key] = prepared
        self.stats = dict(prepared.stats)
        self.stats['intersection_reused'] = reused
        return prepared, deepcopy(prepared.graph) if key is not None else prepared.graph

    @timed('cut.surface')
    def cut_from_to(self, operations, surface_type, parameters, reference_p_id=None, viz=False,
                    *, intersection_cache=None):
        if len(operations) != 1:
            raise SurfaceCutError('invalid_guide', 'One nonclosed guide is required per cut')
        start, end, guide = operations[0]
        guide = [int(v) for v in guide]
        if start == end or len(guide) < 2 or guide[0] != start or guide[-1] != end or len(set(guide)) != len(guide):
            raise SurfaceCutError('invalid_guide', 'Guide must be a simple open mesh-edge chain')
        pm, tol = self.pm, self.tolerance
        source_owners = pm._edge_faces
        guide_edges = [tuple(sorted((a, b))) for a, b in zip(guide, guide[1:])]
        if any(edge not in source_owners for edge in guide_edges):
            raise SurfaceCutError('invalid_guide', 'Guide contains a non-mesh edge')
        surface = ReferenceSurface(surface_type, parameters)
        if np.any(abs(surface.values(pm.v[[start, end]])) > tol):
            raise SurfaceCutError('endpoints_off_surface', 'Both endpoints must lie on the reference surface')
        prepared, graph = self._prepare_intersection(
            surface, () if reference_p_id is None else (reference_p_id,), intersection_cache)
        vertices, boundary_points = prepared.vertices, prepared.boundary
        original_v = np.asarray(pm.v)
        expanded = [guide[0]]
        for a, b in zip(guide, guide[1:]):
            d = original_v[b]-original_v[a]
            points = sorted(boundary_points.get(tuple(sorted((a, b))), ()),
                            key=lambda i: np.dot(vertices[i]-original_v[a], d))
            expanded.extend([*points, b])
        blocked = set(expanded[1:-1])
        graph.remove_nodes_from(blocked)
        graph.remove_edges_from(zip(expanded, expanded[1:]))
        graph.remove_edges_from([(a, b) for a, b, data in graph.edges(data=True) if data.get('limited')])
        if start not in graph or end not in graph or not nx.has_path(graph, start, end):
            raise SurfaceCutError('no_return_path', 'No return path closes this guide at the current resolution')
        # All surface segments are inserted once, reused across alternative paths.
        new_faces, source_faces = prepared.triangulate(self)
        vertices = np.asarray(vertices)
        guide_cut = {tuple(sorted(edge)) for edge in zip(expanded, expanded[1:])}
        paths = nx.shortest_simple_paths(graph, start, end, weight='weight')
        for number, path in enumerate(paths):
            if self.max_paths is not None and number >= self.max_paths:
                raise SurfaceCutError('path_budget_exhausted', 'No separating circle within the path budget')
            self.stats['paths_tested'] += 1
            cycle = nx.Graph()
            cycle.add_edges_from(zip(expanded, expanded[1:]))
            cycle.add_edges_from(zip(path, path[1:]))
            if not nx.is_connected(cycle) or any(degree != 2 for _, degree in cycle.degree):
                continue
            cuts = guide_cut | {tuple(sorted(edge)) for edge in zip(path, path[1:])}
            objects = split_face_components(vertices, new_faces, source_faces, pm, cuts, guide_cut,
                                            partition=prepared.partition)
            if objects is not None:
                if reference_p_id is not None:
                    reference_faces = set(map(int, pm.patch2f[reference_p_id]))
                    if any(set(map(int, part['source_faces'])) <= reference_faces
                           for part in objects):
                        self.stats['reference_only_paths'] = (
                            self.stats.get('reference_only_paths', 0)+1
                        )
                        continue
                self.stats.update(return_length=float(sum(graph[a][b]['weight'] for a, b in zip(path, path[1:]))),
                                  return_path=path, closed=True, separating=True)
                if self.verbose:
                    print(f"Surface cut: {surface_type}, {len(objects)} parts, {self.stats['paths_tested']} path(s)")
                return objects
        raise SurfaceCutError('nonseparating_circle', 'Closed paths do not separate this mesh')

    @timed('cut.intersections')
    def _intersection_graph(self, surface, reference_p_ids=()):
        """Shared mesh/support intersection kernel, independent of guide closure."""
        pm, tol, surface_type = self.pm, self.tolerance, surface.kind
        reference_p_ids = set(reference_p_ids)
        source_owners = pm._edge_faces
        source_edges = set(source_owners)
        self.stats = dict(faces_examined=0, field_evaluations=0, paths_tested=0,
                          unresolved_cells=0, resolution_limited_segments=0, curve_tolerance=self.curve_tolerance)
        vertices = [point.copy() for point in pm.v]
        point_groups = defaultdict(list)
        boundary_points = defaultdict(set)
        segments = defaultdict(set)
        graph = nx.Graph()
        coincident_faces = set()
        original_v = np.asarray(pm.v)
        original_f = np.asarray(pm.f)
        triangles = original_v[original_f]
        triangle_edges = {}
        analytic_bounds = surface_type in {'Cylinder', 'Sphere', 'Cone', 'Torus', 'PlaneEnvelope'}
        convex_inside = surface_type in {'Sphere', 'Cylinder', 'Cone', 'PlaneEnvelope'}
        evaluate = surface._evaluator() if isinstance(surface, ReferenceSurface) else surface.values
        # Shared original-edge roots avoid cracks between adjacent faces.
        def register(point, fid):
            face = original_f[fid]
            tri = triangles[fid]
            distances = np.linalg.norm(tri-point, axis=1)
            if distances.min() <= tol:
                return int(face[np.argmin(distances)])
            owner = ('face', fid)
            if fid not in triangle_edges:
                edges = []
                for a, b in zip(face, (face[1], face[2], face[0])):
                    d = original_v[b]-original_v[a]
                    edges.append((a, b, d, np.dot(d, d)))
                triangle_edges[fid] = edges
            for a, b, d, squared_length in triangle_edges[fid]:
                t = np.dot(point-original_v[a], d)/squared_length
                if -tol <= t <= 1+tol and np.linalg.norm(point-(original_v[a]+t*d)) <= tol:
                    owner = ('edge', *sorted((int(a), int(b))))
                    break
            for index in point_groups[owner]:
                if np.linalg.norm(vertices[index]-point) <= 2*tol:
                    return index
            index = len(vertices)
            vertices.append(point.copy())
            point_groups[owner].append(index)
            if owner[0] == 'edge':
                boundary_points[owner[1:]].add(index)
            return index

        cyclic = np.array([1, 2, 0])
        field_cache, root_cache = {}, {}

        def point_value(point):
            key = tuple(point)
            if key not in field_cache:
                self.stats['field_evaluations'] += 1
                field_cache[key] = evaluate(point[None])[0]
            return field_cache[key]

        def field(points):
            if points.shape == (1, 3):
                return np.array([point_value(points[0])])
            keys = [tuple(point) for point in points]
            missing = list(dict.fromkeys(key for key in keys if key not in field_cache))
            if missing:
                self.stats['field_evaluations'] += len(missing)
                field_cache.update(zip(missing, evaluate(np.asarray(missing))))
            return np.array([field_cache[key] for key in keys])

        def add_segment(a, b, fid, limited=False):
            first, second = register(a, fid), register(b, fid)
            if first != second:
                edge = tuple(sorted((first, second)))
                segments[fid].add(edge)
                graph.add_edge(*edge, weight=float(np.linalg.norm(vertices[first]-vertices[second])), limited=limited)

        def trace(tri, values, fid, depth):
            strictly_inside = np.all(values < -tol)
            if strictly_inside and convex_inside:
                return
            if strictly_inside or np.all(values > tol):
                diameter = np.linalg.norm(tri[cyclic]-tri, axis=1).max()
                distance = min(abs(values)) if surface_type == 'SplineExtrusion' else max(abs(values))
                if distance > diameter+tol:
                    return
            mids = (tri+tri[cyclic])/2
            center = tri.mean(axis=0)
            probes = field(np.vstack([mids, center]))
            # A genuinely coincident face is two-dimensional, not a return path.
            if np.max(abs(values)) <= tol and np.max(abs(probes)) <= tol:
                if depth == 0:
                    coincident_faces.add(fid)
                return
            roots = []
            for i in range(3):
                j = (i+1)%3
                if abs(values[i]) <= tol:
                    roots.append(tri[i])
                if values[i]*values[j] < 0 and abs(values[i]) > tol and abs(values[j]) > tol:
                    key = tuple(sorted((tuple(tri[i]), tuple(tri[j]))))
                    if key not in root_cache:
                        a, b = tri[i], tri[j]
                        direction = b-a
                        t = brentq(
                            lambda t, a=a, direction=direction: point_value(a+t*direction),
                            0., 1., xtol=1e-13,
                        )
                        root_cache[key] = a+t*direction
                    root = root_cache[key]
                    if abs(point_value(root)) <= 2*tol:
                        roots.append(root)
            unique = []
            for point in roots:
                if not any(np.linalg.norm(point-other) <= 2*tol for other in unique):
                    unique.append(point)
            # Sublevel sets of these fields are convex. A triangle whose
            # vertices are all inside cannot hide an interior intersection
            # loop; only zero-valued boundary contacts remain. This avoids
            # recursively sampling the interior of fitted cylinders/spheres.
            if convex_inside and np.all(values <= tol):
                if len(unique) == 2 and abs(point_value((unique[0]+unique[1])/2)) <= self.curve_tolerance:
                    add_segment(*unique, fid)
                return
            linear_error = np.max(abs(probes[:3]-(values+values[cyclic])/2))
            # Near-linear two-crossing cells need no further refinement.
            if len(unique) == 2 and linear_error <= self.curve_tolerance:
                add_segment(*unique, fid)
                return
            if depth >= self.max_depth:
                if len(unique) == 2:
                    a, b = unique
                    chord = np.array([a+t*(b-a) for t in (.25, .5, .75)])
                    limited = np.max(abs(field(chord))) > self.curve_tolerance
                    self.stats['resolution_limited_segments'] += int(limited)
                    add_segment(*unique, fid, limited=limited)
                elif len(unique) > 2:
                    raise SurfaceCutError('ambiguous_intersection', 'Branching intersection at resolution limit')
                else:
                    self.stats['unresolved_cells'] += 1
                return
            # For a plane, equal nonzero signs certify an empty intersection.
            if surface_type == 'Plane' and len(unique) < 2:
                return
            midvalues = probes[:3]
            children = np.array([[tri[0], mids[0], mids[2]], [mids[0], tri[1], mids[1]],
                                 [mids[2], mids[1], tri[2]], [mids[0], mids[1], mids[2]]])
            child_values = np.array([[values[0], midvalues[0], midvalues[2]],
                                     [midvalues[0], values[1], midvalues[1]],
                                     [midvalues[2], midvalues[1], values[2]], midvalues])
            uniform = np.all(child_values > tol, axis=1)
            if surface_type == 'Torus':
                uniform |= np.all(child_values < -tol, axis=1)
            if analytic_bounds and uniform.any():
                uniform[uniform] = surface.excludes_zero(children[uniform], tol)
            else:
                uniform[:] = False
            for points, data in zip(children[~uniform], child_values[~uniform]):
                trace(points, data, fid, depth+1)

        vertex_values = field(original_v)
        values = vertex_values[original_f]
        if surface_type == 'Plane':
            candidates = np.flatnonzero((values.min(axis=1) <= tol) & (values.max(axis=1) >= -tol))
        else:
            diameters = np.max(np.linalg.norm(triangles-np.roll(triangles, -1, axis=1), axis=2), axis=1)
            candidates = np.flatnonzero(np.min(abs(values), axis=1) <= diameters+tol)
        if analytic_bounds:
            uniform = np.all(values[candidates] > tol, axis=1)
            if surface_type == 'Torus':
                uniform |= np.all(values[candidates] < -tol, axis=1)
            selected = candidates[uniform]
            excluded = np.zeros(len(triangles), dtype=bool)
            excluded[selected] = surface.excludes_zero(triangles[selected], tol)
            candidates = candidates[~excluded[candidates]]
        for fid in candidates:
            self.stats['faces_examined'] += 1
            # Existing edges are valid polygonal representations when their
            # endpoints are on the support. Never triangulate a support patch.
            if pm.f2patch[fid] in reference_p_ids:
                coincident_faces.add(int(fid))
                continue
            trace(triangles[fid], values[fid], int(fid), 0)
        # Preserve zero-valued original edges (including support-patch borders).
        for a, b in sorted(source_edges):
            if len(source_owners[(a, b)]) == 2 and all(fid in coincident_faces for fid in source_owners[(a, b)]):
                continue
            if abs(vertex_values[a]) <= tol and abs(vertex_values[b]) <= tol:
                if abs(point_value((original_v[a]+original_v[b])/2)) <= self.curve_tolerance:
                    d = original_v[b]-original_v[a]
                    points = sorted(boundary_points[(a, b)], key=lambda i: np.dot(vertices[i]-original_v[a], d))
                    if graph.has_edge(a, b):
                        graph.remove_edge(a, b)
                    for first, second in zip([a, *points], [*points, b]):
                        graph.add_edge(first, second, weight=float(np.linalg.norm(vertices[first]-vertices[second])))
        return vertices, graph, segments, boundary_points

    @timed('cut.triangulate')
    def _triangulate(self, vertices, segments, boundary_points):
        import triangle
        pm = self.pm
        result, sources = [], []
        affected = {fid for fid, edges in segments.items() if edges}
        for edge, points in boundary_points.items():
            if points:
                affected.update(pm._edge_faces.get(edge, ()))
        for fid, face in enumerate(pm.f):
            if fid not in affected:
                result.append(list(face)); sources.append(fid)
                continue
            constraints = set(segments.get(fid, ()))
            for a, b in zip(face, (face[1], face[2], face[0])):
                d = pm.v[b]-pm.v[a]
                ids = sorted(boundary_points[tuple(sorted((int(a), int(b))))],
                             key=lambda i: np.dot(vertices[i]-pm.v[a], d))
                chain = [int(a), *ids, int(b)]
                links = [tuple(sorted(edge)) for edge in zip(chain, chain[1:])]
                if ids:
                    # The original triangle edge and any longer trace on it
                    # are already represented by this chain. Passing both to
                    # Triangle can stall on nearly collinear overlaps.
                    on_edge = set(chain)
                    atomic = set(links)
                    overlapping = {edge for edge in constraints if edge not in atomic
                                   and edge[0] in on_edge and edge[1] in on_edge}
                    constraints.difference_update(overlapping)
                constraints.update(links)
            if not segments.get(fid) and len(constraints) == 3:
                result.append(list(face)); sources.append(fid)
                continue
            ids = sorted({index for edge in constraints for index in edge})
            local = {index: i for i, index in enumerate(ids)}
            origin = pm.v[face[0]]
            u = pm.v[face[1]]-origin
            u /= np.linalg.norm(u)
            normal = np.cross(pm.v[face[1]]-origin, pm.v[face[2]]-origin)
            normal /= np.linalg.norm(normal)
            basis = np.column_stack((u, np.cross(normal, u)))
            points = (np.asarray([vertices[i] for i in ids])-origin) @ basis
            # Distinct constraint vertices can project to the same point
            # where adaptive segments meet a split triangle boundary.
            # Triangle can crash on these inputs before returning a mesh.
            if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
                raise SurfaceCutError('triangulation_failed', 'Invalid projected constraint vertices')
            data = dict(vertices=points, segments=np.asarray([[local[a], local[b]] for a, b in constraints]))
            try:
                triangulated = triangle.triangulate(data, 'pQ')
            except RuntimeError as error:
                raise SurfaceCutError('triangulation_failed', 'Triangle rejected the cut constraints') from error
            if 'triangles' not in triangulated or len(triangulated['vertices']) != len(ids):
                raise SurfaceCutError('triangulation_failed', 'Intersecting or inconsistent constraints')
            for tri in triangulated['triangles']:
                global_ids = [ids[int(i)] for i in tri]
                xyz = np.asarray([vertices[i] for i in global_ids])
                if np.dot(np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0]), normal) < 0:
                    global_ids[1], global_ids[2] = global_ids[2], global_ids[1]
                result.append(global_ids); sources.append(fid)
        result, sources = np.asarray(result, dtype=int), np.asarray(sources, dtype=int)
        xyz = np.asarray(vertices)[result]
        areas = np.linalg.norm(np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]), axis=1)/2
        source = pm.v[pm.f]
        expected = np.linalg.norm(np.cross(source[:, 1]-source[:, 0], source[:, 2]-source[:, 0]), axis=1)/2
        summed = np.bincount(sources, weights=areas, minlength=len(pm.f))
        if np.any(areas <= 0) or not np.allclose(summed, expected, rtol=1e-8, atol=1e-14*max(expected)):
            raise SurfaceCutError('geometry_changed', 'Source triangle areas were not preserved')
        return result, sources
