"""Experimental implicit-parameter surface cuts without mesh refinement."""

from utils.seg_timing import timed

import networkx as nx
import numpy as np

from cutting.surface import (
    ReferenceSurface,
    SurfaceCutError,
    SurfaceTracingCut,
    split_face_components,
)


class ParametricSurfaceCut:
    """Approximate a parameter-surface cut on the existing face adjacency.

    Faces are classified by the fitted surface's signed implicit field.  The
    separating curve is represented by original mesh edges between opposite
    face labels, so this route inserts no vertices and performs no constrained
    triangulation.  It is intended for reconstruction experiments where the
    final surface will be remeshed.  Topology failures may fall back to the
    exact mesh-intersection implementation.
    """

    def __init__(self, patch_mesh, *, verbose=True, tolerance=None,
                 allow_fallback=True):
        self.pm = patch_mesh
        self.verbose = verbose
        self.allow_fallback = bool(allow_fallback)
        scale = float(np.linalg.norm(np.ptp(np.asarray(patch_mesh.v), axis=0)))
        default = max(1e-7*scale,
                      100*np.finfo(float).eps*np.max(abs(np.asarray(patch_mesh.v))))
        self.tolerance = default if tolerance is None else float(tolerance)
        if self.tolerance <= 0:
            raise ValueError('tolerance must be positive')
        self.stats = {}

    @timed('cut.parametric')
    def cut_from_to(self, operations, surface_type, parameters,
                    reference_p_id=None, viz=False):
        self.stats = {}
        try:
            return self._cut_fast(
                operations, surface_type, parameters,
                reference_p_id=reference_p_id,
            )
        except SurfaceCutError as error:
            self.stats = dict(self.stats, fallback=True,
                              fallback_reason=error.reason)
            if not self.allow_fallback:
                raise
            exact = SurfaceTracingCut(
                self.pm, verbose=self.verbose, tolerance=self.tolerance
            )
            result = exact.cut_from_to(
                operations, surface_type, parameters,
                reference_p_id=reference_p_id, viz=viz,
            )
            self.stats['exact_stats'] = dict(exact.stats)
            return result

    def _cut_fast(self, operations, surface_type, parameters,
                  *, reference_p_id=None):
        if len(operations) != 1:
            raise SurfaceCutError(
                'invalid_guide', 'Parametric cutting currently supports one guide'
            )
        start, end, guide = operations[0]
        guide = [int(vertex) for vertex in guide]
        if (start == end or len(guide) < 2 or guide[0] != start
                or guide[-1] != end or len(set(guide)) != len(guide)):
            raise SurfaceCutError('invalid_guide', 'Guide must be a simple open mesh-edge chain')
        pm = self.pm
        guide_edges = {
            tuple(sorted((first, second)))
            for first, second in zip(guide, guide[1:])
        }
        if any(edge not in pm._edge_faces for edge in guide_edges):
            raise SurfaceCutError('invalid_guide', 'Guide contains a non-mesh edge')

        surface = ReferenceSurface(surface_type, parameters)
        if np.any(abs(surface.values(pm.v[[start, end]])) > self.tolerance):
            raise SurfaceCutError(
                'endpoints_off_surface', 'Both endpoints must lie on the reference surface'
            )
        vertex_values = surface.values(pm.v)
        face_values = surface.values(pm.f_center)
        labels = np.sign(face_values).astype(np.int8)
        near = abs(face_values) <= self.tolerance
        vertex_mean = vertex_values[pm.f].mean(axis=1)
        labels[near] = np.sign(vertex_mean[near]).astype(np.int8)

        # Attach coincident/near-zero faces to a non-guide neighbor.  This
        # retains a fitted reference support as part of one output instead of
        # cutting it out as a zero-thickness component.
        unresolved = set(map(int, np.flatnonzero(labels == 0)))
        while unresolved:
            changed = []
            for face in unresolved:
                votes = []
                for edge in (tuple(sorted(pair)) for pair in zip(
                        pm.f[face], np.roll(pm.f[face], -1))):
                    if edge in guide_edges:
                        continue
                    votes.extend(
                        int(labels[neighbor]) for neighbor in pm._edge_faces[edge]
                        if neighbor != face and labels[neighbor] != 0
                    )
                if votes:
                    labels[face] = 1 if sum(votes) >= 0 else -1
                    changed.append(face)
            if not changed:
                break
            unresolved.difference_update(changed)
        if unresolved:
            labels[list(unresolved)] = 1

        candidates = nx.Graph()
        for edge, owners in pm._edge_faces.items():
            if len(owners) == 2 and labels[owners[0]] != labels[owners[1]]:
                candidates.add_edge(
                    *edge, weight=float(np.linalg.norm(pm.v[edge[0]]-pm.v[edge[1]]))
                )
        candidates.remove_edges_from(guide_edges)
        if start not in candidates or end not in candidates or not nx.has_path(
                candidates, start, end):
            raise SurfaceCutError(
                'parametric_no_return_path',
                'Signed face boundary has no mesh-edge return path between guide endpoints',
            )
        path = nx.shortest_path(candidates, start, end, weight='weight')
        return_edges = {
            tuple(sorted((first, second)))
            for first, second in zip(path, path[1:])
        }
        cuts = guide_edges | return_edges
        result = split_face_components(
            np.asarray(pm.v), np.asarray(pm.f), np.arange(len(pm.f)),
            pm, cuts, guide_edges,
        )
        if result is None or len(result) != 2:
            raise SurfaceCutError(
                'parametric_topology', 'Signed face partition did not produce two valid parts'
            )
        if reference_p_id is not None:
            reference_faces = set(map(int, pm.patch2f[reference_p_id]))
            if any(set(map(int, part['source_faces'])) <= reference_faces for part in result):
                raise SurfaceCutError(
                    'reference_only_path', 'Parametric cut isolated only the reference patch'
                )

        midpoints = np.asarray([
            (pm.v[first]+pm.v[second])/2 for first, second in return_edges
        ]).reshape(-1, 3)
        seam_residual = (float(np.max(abs(surface.values(midpoints))))
                         if len(midpoints) else 0.)
        mixed = np.any(vertex_values[pm.f] < -self.tolerance, axis=1) & np.any(
            vertex_values[pm.f] > self.tolerance, axis=1
        )
        self.stats = dict(
            fallback=False,
            faces_classified=len(pm.f),
            ambiguous_faces=int(np.count_nonzero(mixed)),
            guide_edges=len(guide_edges),
            return_edges=len(return_edges),
            seam_max_abs=seam_residual,
            parts=len(result),
        )
        if self.verbose:
            print(f'Parametric surface cut: {surface_type}, {len(result)} parts; '
                  f'{len(return_edges)} return edge(s)')
        return result
