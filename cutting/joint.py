"""Joint circular cuts through a family of disjoint reference patches.

Unlike a single-guide trace, this mode connects successive guide chains.
Complementary closures partition both ends while preserving coincident faces.
Rotated planar supports use a convex plane envelope.
"""
from utils.seg_timing import timed

from collections import Counter
import time

import networkx as nx
import numpy as np

from cutting.surface import ReferenceSurface, SurfaceCutError, SurfaceTracingCut, split_face_components
from cutting.components import face_components


def _axis(direction):
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    return direction if direction[np.argmax(abs(direction))] > 0 else -direction


def _basis(axis):
    seed = np.eye(3)[np.argmin(abs(axis))]
    first = np.cross(axis, seed)
    first /= np.linalg.norm(first)
    return np.column_stack((first, np.cross(axis, first)))


class PlaneEnvelope:
    kind = 'PlaneEnvelope'

    def __init__(self, normals, offsets):
        self.normals, self.offsets = np.asarray(normals), np.asarray(offsets)

    def values(self, points):
        return np.max(np.asarray(points) @ self.normals.T + self.offsets, axis=1)

    def excludes_zero(self, triangles, tolerance):
        values = np.asarray(triangles) @ self.normals.T + self.offsets
        lower = values.min(axis=1).max(axis=1)
        roundoff = 64*np.finfo(float).eps * (
            np.max(np.abs(triangles), axis=(1, 2)) + np.max(np.abs(self.offsets))
        )
        return lower > tolerance + roundoff


class JointSurfaceCut:
    def __init__(self, patch_mesh, *, verbose=True, tolerance=None, max_depth=7,
                 angle_tolerance=.1):
        self.pm, self.verbose = patch_mesh, verbose
        self.scale = float(np.linalg.norm(np.ptp(patch_mesh.v, axis=0)))
        self.tolerance = max(2e-6*self.scale, 1e-12) if tolerance is None else tolerance
        self.max_depth = max_depth
        if not 0 <= angle_tolerance < 1:
            raise ValueError('angle_tolerance must be a fraction in [0, 1)')
        self.angle_tolerance = angle_tolerance
        self.stats = {}

    def _angular_pattern(self, guides, references, axis, origin):
        """Project to the rotation plane; paired lines use their common center.

        Each incident reference patch contributes one angular representative,
        so the two sides of a repeated tooth do not count as two sectors.
        The tolerance is relative to the ideal sector angle 2*pi/N.
        """
        positions = {}
        for chain in guides:
            owners = {int(self.pm.f2patch[face]) for a, b in zip(chain, chain[1:])
                      for face in self.pm._edge_faces[tuple(sorted((a, b)))]} & references
            for owner in owners:
                positions.setdefault(owner, []).extend(self.pm.v[chain])
        if len(positions) < 3:
            return None
        xy = (np.array([np.mean(points, axis=0) for points in positions.values()])-origin) @ _basis(axis)
        if np.any(np.linalg.norm(xy, axis=1) <= self.tolerance):
            return None
        angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
        gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
        ideal = 2*np.pi/len(angles)
        error = float(max(abs(gaps-ideal)))
        return dict(angular_count=len(angles), angular_error=error,
                    angular_relative_error=error/ideal,
                    angular_regular=error <= self.angle_tolerance*ideal+1e-10)

    def _plane_axes(self, nodes):
        """Recover a rotation axis when earlier cuts removed cylindrical patches.

        Repeated planar supports have normals on a circle on the unit sphere.
        Its plane normal is the rotation direction; their offsets locate the
        axis in the transverse plane. Candidates still need all later guards.
        """
        planes = [node['params'] for _, node in nodes if node['type'] == 'Plane']
        if len(planes) < 3:
            return []
        normals = np.array([p['normal']/np.linalg.norm(p['normal']) for p in planes])
        offsets = np.array([p['offset']/np.linalg.norm(p['normal']) for p in planes])
        values, vectors = np.linalg.eigh(normals.T @ normals/len(normals))
        gaps = np.diff(values)
        distinct = int(np.argmax(gaps))
        if gaps[distinct] < 1e-3 or gaps[1-distinct] > .02*gaps[distinct]:
            return []
        guess = _axis(vectors[:, 0 if distinct == 0 else 2])
        center = self.pm.v.mean(axis=0)
        axes = [(guess, center-np.dot(center, guess)*guess)]
        signs = np.where(normals @ guess >= 0, 1., -1.)
        normals, offsets = normals*signs[:, None], offsets*signs
        families = []
        for i, axial in enumerate(normals @ guess):
            if not 1e-4 < axial < 1-1e-4:
                continue
            for family in families:
                if abs(axial-family[0]) < 1e-4:
                    family[1].append(i); break
            else:
                families.append((axial, [i]))
        for _, ids in families:
            if len(ids) < 3:
                continue
            n, d = normals[ids], offsets[ids]
            _, singular, right = np.linalg.svd(n-n.mean(axis=0), full_matrices=False)
            if singular[1] <= 1e-6 or singular[-1] > 1e-4*singular[1]:
                continue
            direction = _axis(right[-1])
            basis = _basis(direction)
            matrix = np.column_stack((n @ basis, -np.ones(len(n))))
            solution, _, rank, _ = np.linalg.lstsq(matrix, -d, rcond=None)
            if rank == 3 and np.max(abs(matrix @ solution+d)) <= self.tolerance:
                axes.append((direction, basis @ solution[:2]))
        return axes

    def _same_support(self, first, second):
        kind, a, b = first['type'], first['params'], second['params']
        if kind != second['type'] or kind not in ReferenceSurface.TYPES:
            return False
        tol = self.tolerance
        if kind == 'Plane':
            na, nb = _axis(a['normal']), _axis(b['normal'])
            da = a['offset']/np.linalg.norm(a['normal'])*np.sign(np.dot(na, a['normal']))
            db = b['offset']/np.linalg.norm(b['normal'])*np.sign(np.dot(nb, b['normal']))
            return np.linalg.norm(na-nb) < 1e-5 and abs(da-db) <= tol
        if kind in {'Cylinder', 'Cone', 'Torus'} and np.linalg.norm(_axis(a['axis'])-_axis(b['axis'])) >= 1e-5:
            return False
        if kind == 'Cylinder':
            return (np.linalg.norm(np.cross(a['axis_point']-b['axis_point'], _axis(a['axis']))) <= tol
                    and abs(a['radius']-b['radius']) <= tol)
        if kind == 'Sphere':
            return np.linalg.norm(a['center']-b['center']) <= tol and abs(a['radius']-b['radius']) <= tol
        if kind == 'Cone':
            return (np.dot(a['axis'], b['axis']) > 0
                    and np.linalg.norm(a['apex']-b['apex']) <= tol
                    and abs(a['half_angle']-b['half_angle']) < 1e-5)
        if kind == 'Torus':
            return (np.linalg.norm(a['center']-b['center']) <= tol
                    and max(abs(a[k]-b[k]) for k in ('major_radius', 'minor_radius')) <= tol)
        return False

    @timed('cut.joint_candidates')
    def candidates(self):
        """Infer supports from geometry, without model IDs or patch merging."""
        pm, tol = self.pm, self.tolerance
        adjacent = {p for a, b, e in pm.graph.edges(data=True) if e.get('border_type') == 1
                    for p in (a, b)}
        nodes = []
        for p, node in pm.graph.nodes(data=True):
            if p not in adjacent or node.get('type') not in ReferenceSurface.TYPES:
                continue
            try:
                support = ReferenceSurface(node['type'], node['params'])
            except SurfaceCutError:
                continue
            nodes.append((p, dict(node, params=support.params)))
        models = dict(nodes)
        axes = []
        for _, node in sorted(nodes, key=lambda x: -len(x[1].get('f', ()))):
            if node['type'] == 'Cylinder':
                p = node['params']; direction = _axis(p['axis'])
                origin = p['axis_point']-np.dot(p['axis_point'], direction)*direction
                if not any(np.linalg.norm(direction-a) < 1e-5 and np.linalg.norm(origin-o) <= tol for a, o in axes):
                    axes.append((direction, origin))
        if not axes:
            for direction, origin in reversed(self._plane_axes(nodes)):
                if not any(np.linalg.norm(direction-a) < 1e-5 and np.linalg.norm(origin-o) <= tol
                           for a, o in axes):
                    axes.append((direction, origin))
        groups = []
        for p, node in nodes:
            for group in groups:
                if self._same_support(models[group[0]], node):
                    group.append(p)
                    break
            else:
                groups.append([p])
        proposals = []
        for group in groups:
            if len(group) < 2:
                continue
            node = models[group[0]]
            support = ReferenceSurface(node['type'], node['params'])
            support_axes = axes
            if not support_axes and support.kind == 'Plane':
                direction = _axis(support.params['normal'])
                center = np.mean([pm.v[pm.patch2v[p]].mean(axis=0) for p in group], axis=0)
                support_axes = [(direction, center-np.dot(center, direction)*direction)]
            for axis, origin in support_axes:
                proposals.append((group, support, axis, origin, False))
        for axis, origin in axes:
            families = []
            for p, node in nodes:
                if node['type'] != 'Plane':
                    continue
                params = node['params']; normal = params['normal']/np.linalg.norm(params['normal'])
                offset = params['offset']/np.linalg.norm(params['normal'])
                if np.dot(normal, axis) < 0:
                    normal, offset = -normal, -offset
                axial, distance = np.dot(normal, axis), offset+np.dot(normal, origin)
                if not 1e-4 < axial < 1-1e-4:
                    continue
                for family in families:
                    if abs(axial-family[0][3]) < 1e-5 and abs(distance-family[0][4]) <= tol:
                        family.append((p, normal, offset, axial, distance)); break
                else:
                    families.append([(p, normal, offset, axial, distance)])
            for family in families:
                if len(family) < 3:
                    continue
                group = [row[0] for row in family]
                support = PlaneEnvelope([row[1] for row in family], [row[2] for row in family])
                proposals.append((group, support, axis, origin, True))
        result = []
        for group, support, axis, origin, rotated in proposals:
            group_set = set(group)
            if any(pm.graph.has_edge(a, b) for i, a in enumerate(group) for b in group[i+1:]):
                continue
            if any(np.max(abs(support.values(pm.v[pm.patch2v[p]]))) > 4*tol for p in group):
                continue
            required = set()
            for a, b, edge in pm.graph.edges(data=True):
                if edge.get('border_type') != 1 or not ({a, b} & group_set):
                    continue
                for line in edge['border_v']:
                    if line[0] != line[-1] and np.max(abs(support.values(pm.v[line]))) <= 4*tol:
                        required.update(tuple(sorted((int(u), int(v)))) for u, v in zip(line, line[1:]))
            guide_graph = nx.Graph(); guide_graph.add_edges_from(sorted(required))
            chains = []
            for component in nx.connected_components(guide_graph):
                subgraph = guide_graph.subgraph(component)
                ends = sorted(p for p, degree in subgraph.degree if degree == 1)
                if len(ends) != 2 or any(degree > 2 for _, degree in subgraph.degree):
                    break
                chains.append(nx.shortest_path(subgraph, *ends))
            else:
                if len(chains) < 2:
                    continue
                pattern = self._angular_pattern(chains, group_set, axis, origin)
                if pattern is None:
                    continue
                projected = np.array([pm.v[chain].mean(axis=0)-origin for chain in chains]) @ _basis(axis)
                angles = np.arctan2(projected[:, 1], projected[:, 0])
                order = np.argsort(angles)
                result.append(dict(reference_patches=group, support=support, axis=axis, origin=origin,
                                   rotated=rotated, guides=[chains[i] for i in order], required=required,
                                   **pattern))
        # Equal-angle spacing is a cheap priority hint, not an existence test:
        # unevenly spaced guides can still form a valid separating circle.
        return sorted(result, key=lambda c: (not c['angular_regular'], -len(c['required']),
                                             c['rotated'], c['reference_patches'][0]))

    @timed('cut.joint')
    def cut(self, candidate=None):
        candidates = self.candidates() if candidate is None else [candidate]
        uses = Counter(tuple(proposal['reference_patches']) for proposal in candidates)
        intersection_cache = {}
        failed_geometry = {}
        failures = []
        for proposal in candidates:
            references = tuple(proposal['reference_patches'])
            support = SurfaceTracingCut._intersection_key(proposal['support'], references)
            key = (support, tuple(map(tuple, proposal['guides']))) if support is not None else None
            if key in failed_geometry:
                failures.append(dict(reference_patches=proposal['reference_patches'], reason=failed_geometry[key]))
                continue
            try:
                cache = intersection_cache if uses[references] > 1 else None
                return self._cut(proposal, intersection_cache=cache)
            except SurfaceCutError as error:
                if key is not None:
                    failed_geometry[key] = error.reason
                failures.append(dict(reference_patches=proposal['reference_patches'], reason=error.reason))
        self.stats = dict(candidates=len(candidates), failures=failures)
        return False, []

    def _complementary_cuts(self, vertices, faces, sources, proposal, cycles,
                            required, curve_tolerance):
        """Combine closures as a solid partition, rather than isolating supports.

        Cutting both boundaries can isolate coincident reference patches. Their
        owner is determined by the solid's inward normal: for outward n and
        increasing support field F, F(x-eps*n)<0 assigns the patch to F<0.
        Restore connections between regions on the same side. Ambiguous sides
        leave the existing single-circle fallback available.
        """
        barriers = set().union(*cycles)
        groups = face_components(faces, barriers)
        reference = np.isin(self.pm.f2patch[sources], proposal['reference_patches'])
        triangles = vertices[faces]
        centers = triangles.mean(axis=1)
        support = proposal['support']
        values = support.values(centers)
        labels = np.empty(len(faces), dtype=int)
        membership = np.empty(len(faces), dtype=int)
        nonreference = []
        step = max(curve_tolerance, 10*self.tolerance)
        for region, ids in enumerate(groups):
            sides = []
            coincident = ids[reference[ids]]
            other = ids[~reference[ids]]
            if len(coincident):
                tri = triangles[coincident]
                normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
                lengths = np.linalg.norm(normal, axis=1)
                if np.any(lengths == 0):
                    return None
                normal /= lengths[:, None]
                center = centers[coincident]
                derivative = (support.values(center+step*normal)
                              - support.values(center-step*normal))/(2*step)
                if np.all(derivative > 1e-3):
                    sides.append(-1)
                elif np.all(derivative < -1e-3):
                    sides.append(1)
                else:
                    return None
            if len(other):
                negative = np.any(values[other] < -curve_tolerance)
                positive = np.any(values[other] > curve_tolerance)
                if negative == positive:
                    return None
                sides.append(-1 if negative else 1)
            if len(set(sides)) != 1:
                return None
            labels[ids] = sides[0]
            membership[ids] = region
            nonreference.append(bool(len(other)))

        owners = {edge: [] for edge in barriers}
        for fid, face in enumerate(faces):
            for a, b in zip(face, (face[1], face[2], face[0])):
                edge = tuple(sorted((int(a), int(b))))
                if edge in owners:
                    owners[edge].append(fid)
        cuts = set()
        restored = nx.Graph()
        restored.add_nodes_from(range(len(groups)))
        for edge, incident in owners.items():
            if len(incident) > 2:
                return None
            if len(incident) != 2:
                continue
            a, b = incident
            if labels[a] != labels[b]:
                cuts.add(edge)
            else:
                restored.add_edge(membership[a], membership[b])
        # Every guide must still separate; no support-only sheet may survive.
        if any(edge not in cuts for edge in required if len(owners.get(edge, ())) == 2):
            return None
        if any(not any(nonreference[i] for i in component)
               for component in nx.connected_components(restored)):
            return None
        return cuts

    def _cut(self, proposal, *, intersection_cache=None):
        start = time.perf_counter()
        pm = self.pm
        kernel = SurfaceTracingCut(pm, verbose=False, tolerance=self.tolerance, max_depth=self.max_depth)
        prepared, graph = kernel._prepare_intersection(
            proposal['support'], proposal['reference_patches'], intersection_cache)
        vertices, boundary = prepared.vertices, prepared.boundary
        guides = []
        for chain in proposal['guides']:
            expanded = [chain[0]]
            for a, b in zip(chain, chain[1:]):
                direction = pm.v[b]-pm.v[a]
                points = sorted(boundary.get(tuple(sorted((a, b))), ()),
                                key=lambda p: np.dot(vertices[p]-pm.v[a], direction))
                expanded.extend([*points, b])
            guides.append(expanded)
        endpoints = {p for chain in guides for p in (chain[0], chain[-1])}
        graph.remove_nodes_from({p for chain in guides for p in chain[1:-1]})
        graph.remove_edges_from([edge for chain in guides for edge in zip(chain, chain[1:])])
        graph.remove_edges_from([(a, b) for a, b, data in graph.edges(data=True) if data.get('limited')])
        links = {}
        for i, first in enumerate(guides):
            second = guides[(i+1) % len(guides)]
            for a in (0, 1):
                for b in (0, 1):
                    source, target = first[-1 if a == 0 else 0], second[0 if b == 0 else -1]
                    blocked = endpoints-{source, target}

                    def weight(left, right, data):
                        return None if left in blocked or right in blocked else data['weight']

                    try:
                        path = nx.shortest_path(graph, source, target, weight=weight)
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        continue
                    length = sum(graph[u][v]['weight'] for u, v in zip(path, path[1:]))
                    links[i, a, b] = (length, path)
        solutions = []
        for initial in (0, 1):
            states = {initial: (0., [initial], [])}
            for i in range(len(guides)):
                following = {}
                for state, (cost, orientations, paths) in states.items():
                    for target in ((initial,) if i == len(guides)-1 else (0, 1)):
                        link = links.get((i, state, target))
                        if link is not None and cost+link[0] < following.get(target, (np.inf,))[0]:
                            following[target] = (cost+link[0], orientations+[target], paths+[link[1]])
                states = following
            solutions.extend(states.values())
        closures = []
        for cost, orientations, paths in sorted(solutions, key=lambda s: s[0]):
            cycle = nx.Graph()
            for chain in guides+paths:
                cycle.add_edges_from(zip(chain, chain[1:]))
            if not nx.is_connected(cycle) or any(degree != 2 for _, degree in cycle.degree):
                continue
            edges = {tuple(sorted(edge)) for edge in cycle.edges}
            if not any(edges == old_edges for _, old_edges in closures):
                closures.append((cost, edges))
        if not closures:
            raise SurfaceCutError('no_joint_circle', 'No simple circle connects all guide chains')
        faces, sources = prepared.triangulate(kernel)
        vertices = np.asarray(vertices)
        required = {tuple(sorted(edge)) for chain in guides for edge in zip(chain, chain[1:])}
        attempts = []
        if len(closures) > 1:
            combined = self._complementary_cuts(vertices, faces, sources, proposal,
                                                [edges for _, edges in closures], required,
                                                kernel.curve_tolerance)
            if combined is not None:
                attempts.append((sum(cost for cost, _ in closures), combined, 'complementary'))
        attempts.extend((cost, edges, 'single') for cost, edges in closures)
        for cost, edges, mode in attempts:
            objects = split_face_components(vertices, faces, sources, pm, edges, required,
                                            partition=prepared.partition)
            if objects is None:
                continue
            self.stats = dict(kernel.stats, reference_patches=proposal['reference_patches'],
                              surface_type=proposal['support'].kind, rotated=proposal['rotated'],
                              guide_chains=len(guides), connector_length=cost, closed=True,
                              closure_mode=mode,
                              closed_circles=len(closures) if mode == 'complementary' else 1,
                              connector_lengths=[length for length, _ in closures],
                              separating=True, objects=len(objects), seconds=time.perf_counter()-start)
            self.stats.update({key: proposal[key] for key in ('angular_count', 'angular_error',
                                'angular_relative_error', 'angular_regular') if key in proposal})
            if self.verbose:
                print(f"[JOINT-CUT] {len(guides)} guides, {len(objects)} components; "
                      f"support={self.stats['surface_type']}; closure={mode}")
            return True, objects
        raise SurfaceCutError('no_joint_circle', 'No simple separating circle connects all guide chains')
