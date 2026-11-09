"""Reference-surface intersection graphs and shortest separating return paths.

Intersection curves are polygonal approximations on the ORIGINAL triangles.
No cap is generated. A return path is accepted only if its union with the
guide is a simple closed cycle that separates the refined face adjacency.
"""
from utils.seg_timing import timed

from collections import defaultdict

import networkx as nx
import numpy as np
from scipy.optimize import brentq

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
        x = np.asarray(points, dtype=float).reshape(-1, 3)
        p, kind = self.params, self.kind
        if kind == 'Plane':
            normal = p['normal']
            key = (normal.dtype.str, normal.shape, normal.tobytes())
            if getattr(self, '_normal_key', None) != key:
                self._normal_length = np.linalg.norm(normal)
                self._normal_key = key
            return (x @ p['normal']+p['offset'])/self._normal_length
        if kind == 'Sphere':
            return np.linalg.norm(x-p['center'], axis=1)-p['radius']
        if kind == 'SplineExtrusion':
            return surface_residuals(p, x, signed=True, _profile=self.profile)[0]
        origin = p['apex'] if kind == 'Cone' else p.get('axis_point', p.get('center'))
        q = x-origin
        direction = p['axis']
        key = (direction.dtype.str, direction.shape, direction.tobytes())
        if getattr(self, '_axis_key', None) != key:
            self._unit_axis = direction/np.linalg.norm(direction)
            self._axis_key = key
        axis = self._unit_axis
        z = q @ axis
        rho = np.linalg.norm(q-z[:, None]*axis, axis=1)
        if kind == 'Cylinder':
            return rho-p['radius']
        if kind == 'Cone':
            angle = np.asarray(p['half_angle'])
            key = (angle.dtype.str, angle.tobytes())
            if getattr(self, '_angle_key', None) != key:
                self._cos_angle = np.cos(p['half_angle'])
                self._sin_angle = np.sin(p['half_angle'])
                self._angle_key = key
            return rho*self._cos_angle-z*self._sin_angle
        return np.hypot(rho-p['major_radius'], z)-p['minor_radius']


@timed('cut.separate')
def split_face_components(vertices, faces, source_faces, pm, cuts, required_cuts=()):
    """Shared topology partition: cut edges, retain source patch ownership."""
    edge_faces = defaultdict(list)
    for fid, face in enumerate(faces):
        for a, b in zip(face, (face[1], face[2], face[0])):
            edge_faces[tuple(sorted((int(a), int(b))))].append(fid)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(faces)))
    for edge, owners in edge_faces.items():
        if len(owners) > 2:
            raise SurfaceCutError('non_manifold_result', 'An edge has more than two incident faces')
        if len(owners) == 2 and edge not in cuts:
            graph.add_edge(*owners)
    components = list(nx.connected_components(graph))
    if len(components) < 2:
        return None
    membership = {fid: i for i, group in enumerate(components) for fid in group}
    required = [edge_faces[edge] for edge in required_cuts if len(edge_faces[edge]) == 2]
    if not required or any(membership[a] == membership[b] for a, b in required):
        return None
    if not any(len(owners) == 2 and membership[owners[0]] != membership[owners[1]]
               for edge, owners in edge_faces.items() if edge in cuts):
        return None
    objects = []
    for group in components:
        ids = np.asarray(sorted(group), dtype=int)
        selected = faces[ids]
        used, inverse = np.unique(selected, return_inverse=True)
        patches = defaultdict(list)
        for local, fid in enumerate(ids):
            patches[int(pm.f2patch[source_faces[fid]])].append(local)
        objects.append(dict(v=vertices[used].copy(), f=inverse.reshape(-1, 3),
                            patch=list(patches.values()),
                            source_faces=np.asarray(source_faces)[ids].copy()))
    return objects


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

    @timed('cut.surface')
    def cut_from_to(self, operations, surface_type, parameters, reference_p_id=None, viz=False):
        if len(operations) != 1:
            raise SurfaceCutError('invalid_guide', 'One nonclosed guide is required per cut')
        start, end, guide = operations[0]
        guide = [int(v) for v in guide]
        if start == end or len(guide) < 2 or guide[0] != start or guide[-1] != end or len(set(guide)) != len(guide):
            raise SurfaceCutError('invalid_guide', 'Guide must be a simple open mesh-edge chain')
        pm, tol = self.pm, self.tolerance
        source_owners = pm._edge_faces
        source_edges = set(source_owners)
        guide_edges = [tuple(sorted((a, b))) for a, b in zip(guide, guide[1:])]
        if any(edge not in source_edges for edge in guide_edges):
            raise SurfaceCutError('invalid_guide', 'Guide contains a non-mesh edge')
        surface = ReferenceSurface(surface_type, parameters)
        if np.any(abs(surface.values(pm.v[[start, end]])) > tol):
            raise SurfaceCutError('endpoints_off_surface', 'Both endpoints must lie on the reference surface')
        vertices, graph, segments, boundary_points = self._intersection_graph(
            surface, () if reference_p_id is None else (reference_p_id,))
        original_v = np.asarray(pm.v)
        expanded = [guide[0]]
        for a, b in zip(guide, guide[1:]):
            d = original_v[b]-original_v[a]
            points = sorted(boundary_points[tuple(sorted((a, b)))],
                            key=lambda i: np.dot(vertices[i]-original_v[a], d))
            expanded.extend([*points, b])
        blocked = set(expanded[1:-1])
        graph.remove_nodes_from(blocked)
        graph.remove_edges_from(zip(expanded, expanded[1:]))
        graph.remove_edges_from([(a, b) for a, b, data in graph.edges(data=True) if data.get('limited')])
        if start not in graph or end not in graph or not nx.has_path(graph, start, end):
            raise SurfaceCutError('no_return_path', 'No return path closes this guide at the current resolution')
        # All surface segments are inserted once, reused across alternative paths.
        new_faces, source_faces = self._triangulate(vertices, segments, boundary_points)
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
            objects = split_face_components(vertices, new_faces, source_faces, pm, cuts, guide_cut)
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
        def field(points):
            points = np.asarray(points)
            if points.shape == (1, 3):
                key = tuple(points[0])
                if key not in field_cache:
                    self.stats['field_evaluations'] += 1
                    field_cache[key] = surface.values(np.asarray([key]))[0]
                return np.array([field_cache[key]])
            keys = [tuple(point) for point in points]
            missing = list(dict.fromkeys(key for key in keys if key not in field_cache))
            if missing:
                self.stats['field_evaluations'] += len(missing)
                field_cache.update(zip(missing, surface.values(np.asarray(missing))))
            return np.array([field_cache[key] for key in keys])

        def add_segment(a, b, fid, limited=False):
            first, second = register(a, fid), register(b, fid)
            if first != second:
                edge = tuple(sorted((first, second)))
                segments[fid].add(edge)
                graph.add_edge(*edge, weight=float(np.linalg.norm(vertices[first]-vertices[second])), limited=limited)

        def trace(tri, values, fid, depth):
            diameter = max(np.linalg.norm(tri[(i+1)%3]-tri[i]) for i in range(3))
            if (np.all(values > tol) or np.all(values < -tol)) and min(abs(values)) > diameter+tol:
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
                            lambda t, a=a, direction=direction: field((a+t*direction)[None])[0],
                            0., 1., xtol=1e-13,
                        )
                        root_cache[key] = a+t*direction
                    root = root_cache[key]
                    if abs(field(root[None])[0]) <= 2*tol:
                        roots.append(root)
            unique = []
            for point in roots:
                if not any(np.linalg.norm(point-other) <= 2*tol for other in unique):
                    unique.append(point)
            # Sublevel sets of these fields are convex. A triangle whose
            # vertices are all inside cannot hide an interior intersection
            # loop; only zero-valued boundary contacts remain. This avoids
            # recursively sampling the interior of fitted cylinders/spheres.
            if surface_type in {'Sphere', 'Cylinder', 'Cone', 'PlaneEnvelope'} and np.all(values <= tol):
                if len(unique) == 2 and abs(field(((unique[0]+unique[1])/2)[None])[0]) <= self.curve_tolerance:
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
            children = [([tri[0], mids[0], mids[2]], [values[0], midvalues[0], midvalues[2]]),
                        ([mids[0], tri[1], mids[1]], [midvalues[0], values[1], midvalues[1]]),
                        ([mids[2], mids[1], tri[2]], [midvalues[2], midvalues[1], values[2]]),
                        ([mids[0], mids[1], mids[2]], list(midvalues))]
            for points, data in children:
                trace(np.asarray(points), np.asarray(data), fid, depth+1)

        vertex_values = field(original_v)
        diameters = np.max(np.linalg.norm(triangles-np.roll(triangles, -1, axis=1), axis=2), axis=1)
        values = vertex_values[original_f]
        candidates = np.flatnonzero(np.min(abs(values), axis=1) <= diameters+tol)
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
                if abs(field(((original_v[a]+original_v[b])/2)[None])[0]) <= self.curve_tolerance:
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
                constraints.update(tuple(sorted(edge)) for edge in zip([int(a), *ids], [*ids, int(b)]))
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
            data = dict(vertices=points, segments=np.asarray([[local[a], local[b]] for a, b in constraints]))
            triangulated = triangle.triangulate(data, 'pQ')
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
