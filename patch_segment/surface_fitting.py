"""Analytic surface acceptance shared by coarse patches, VSA and merging."""

import numpy as np

from primitive_fitting.fitting import PrimitiveFitting
from primitive_fitting.geometry_primitive import Cone, _distance_tolerance
from primitive_fitting.parameters import named_parameters, parameters_valid
from primitive_fitting.spline_extrusion import surface_residuals
from utils.seg_timing import stage


SURFACE_METHODS = {
    'Plane': 'fit_planar', 'Cylinder': 'fit_cylinder', 'Sphere': 'fit_sphere',
    'Cone': 'fit_cone', 'Torus': 'fit_torus', 'SplineExtrusion': 'fit_spline_extrusion',
}
ANALYTIC_METHODS = {kind: method for kind, method in SURFACE_METHODS.items()
                    if kind != 'SplineExtrusion'}
# Independent geometric parameter counts, used as an anti-fragmentation
# complexity proxy, not a statistical model-selection theorem.
ANALYTIC_COMPLEXITY = dict(Plane=3, Cylinder=5, Sphere=4, Cone=6, Torus=7)
TERMINAL_FIT_THRESHOLD = .99
# Bound speculative nonlinear fits for every adjacent pair in the merge queue.
UNSUPPORTED_MERGE_MAX_NFEV = 64
SPECULATIVE_PROBE_RATE = .65


def spline_complexity(params):
    count = len(params['spline_control_points'])
    if params['spline_periodic']:
        count -= params['spline_degree']  # periodic end controls repeat
    return 2*count+7


class SurfaceFitter:
    """Fit named analytic or B-spline extrusion supports; a direction is not a fit."""

    def __init__(self, v, f, fitter=None, threshold=.9):
        self.fitter = fitter if fitter is not None else PrimitiveFitting(v, f)
        self.threshold = threshold
        self.calls = {name: 0 for name in SURFACE_METHODS}

    def acceptance_threshold(self, kind):
        """Return the inlier threshold appropriate for a model's flexibility."""
        return max(self.threshold, TERMINAL_FIT_THRESHOLD) if kind == 'Torus' else self.threshold

    def accepts_rate(self, kind, rate):
        return rate > self.acceptance_threshold(kind)

    def fit(self, face_ids, preferred=(), groups=(), accept=None, *, allow_spline=True):
        # Plane is inexpensive and always tried first. Existing curved types
        # provide an ordering hint and keep the full solve on supported types.
        analytic_preferred = [kind for kind in preferred if kind in ANALYTIC_METHODS]
        order = list(dict.fromkeys(('Plane', *analytic_preferred, *ANALYTIC_METHODS)))
        if allow_spline:
            order.append('SplineExtrusion')
        speculative = {'Cone', 'Torus'}.difference(analytic_preferred)
        return self._fit_types(face_ids, order, groups, accept, speculative)

    def fit_spline(self, face_ids):
        """Final fallback after analytic fitting and VSA have been evaluated."""
        return self._fit_types(face_ids, ('SplineExtrusion',), (), None)

    def _fit_types(self, face_ids, order, groups, accept, speculative=()):
        for kind in order:
            if kind not in SURFACE_METHODS:
                continue
            self.calls[kind] += 1
            with stage('fit.'+kind):
                fit = getattr(self.fitter, SURFACE_METHODS[kind])
                if kind in speculative:
                    rate, params = fit(face_ids, max_nfev=UNSUPPORTED_MERGE_MAX_NFEV if groups else None,
                                       probe_rate=SPECULATIVE_PROBE_RATE)
                else:
                    rate, params = fit(face_ids)
            if (self.accepts_rate(kind, rate) and parameters_valid(params)
                    and all(self.accepts(kind, params, group, face_ids) for group in groups)
                    and (accept is None or accept(kind, params))):
                return {'type': kind, 'params': named_parameters(kind, params), 'fit_rate': rate}
        return {'type': 'Others', 'params': np.empty(0), 'fit_rate': 0.0}

    @staticmethod
    def normals_at(kind, params, points):
        if kind == 'SplineExtrusion':
            return surface_residuals(params, points)[1]
        if kind == 'Plane':
            return np.broadcast_to(params[:3], points.shape)
        q = points - params[:3]
        if kind == 'Sphere':
            return q
        axis = params[3:6]
        radial = q - np.outer(q @ axis, axis)
        if kind == 'Cylinder':
            return radial
        radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-300)
        if kind == 'Cone':
            return radial*np.cos(params[6]) - axis*np.sin(params[6])
        return q - radial*params[6]

    @staticmethod
    def has_supported_crease(samples, first, second):
        """Keep a persistent break corroborated by both fitted surface normals."""
        points, first_normals, second_normals = samples
        if not len(points) or any(node['type'] not in ANALYTIC_METHODS
                                  for node in (first, second)):
            return False
        predicted = []
        for node in (first, second):
            normals = SurfaceFitter.normals_at(node['type'], node['params'], points)
            length = np.linalg.norm(normals, axis=1, keepdims=True)
            predicted.append(normals / np.maximum(length, 1e-300))
        a, b = predicted
        measured_jump = abs(np.einsum('ij,ij->i', first_normals, second_normals))
        fitted_jump = abs(np.einsum('ij,ij->i', a, b))
        a_agrees = abs(np.einsum('ij,ij->i', a, first_normals))
        b_agrees = abs(np.einsum('ij,ij->i', b, second_normals))
        sharp = np.cos(np.deg2rad(22.5))
        agrees = np.cos(np.deg2rad(10))
        corroborated = ((measured_jump < sharp) & (fitted_jump < sharp)
                        & (a_agrees >= agrees) & (b_agrees >= agrees))
        return np.mean(corroborated) > .5

    def accepts_seam(self, samples, kind=None, params=None):
        """Require one smooth surface normal to explain BOTH sides of an interface.

        The 40-degree bound is a necessary consequence of the fitters' maximum
        20-degree normal tolerance, not a flat/convex/concave type restriction.
        """
        points, first, second = samples
        if not len(points):
            return True
        if kind is None:
            alignment = np.abs(np.einsum('ij,ij->i', first, second))
            # Each side may reject a different fraction (1-threshold).
            # Their common inliers must exceed 2*threshold-1, not threshold.
            return np.mean(alignment >= np.cos(np.deg2rad(40))) > 2*self.threshold - 1
        predicted = self.normals_at(kind, params, points)
        length = np.linalg.norm(predicted, axis=1)
        predicted = predicted / np.maximum(length[:, None], 1e-300)
        tolerance = np.cos(np.deg2rad(10 if kind == 'Plane' else 20))
        first_ok = (length > 0) & (np.abs(np.einsum('ij,ij->i', predicted, first)) >= tolerance)
        second_ok = (length > 0) & (np.abs(np.einsum('ij,ij->i', predicted, second)) >= tolerance)
        return min(np.mean(first_ok), np.mean(second_ok)) > self.threshold

    def accepts(self, kind, params, face_ids, scale_faces=None):
        """Validate the SAME surface on a constituent; do not absorb small outliers."""
        return self.accepts_rate(kind, self.score(kind, params, face_ids, scale_faces))

    @staticmethod
    def analytic_distances(kind, params, points, *, axial_tolerance=None):
        """Unsigned vertex residuals on an analytic support."""
        if kind == 'Plane':
            return np.abs(points @ params[:3] + params[3])
        if kind == 'Cone' and axial_tolerance is None:
            return Cone._cone_distances(points, params[:3], params[3:6], params[6])
        q = points - params[:3]
        if kind == 'Sphere':
            return np.abs(np.linalg.norm(q, axis=1) - params[3])
        axis = params[3:6]
        z = q @ axis
        rho = np.linalg.norm(q - np.outer(z, axis), axis=1)
        if kind == 'Cylinder':
            return np.abs(rho - params[6])
        if kind == 'Cone':
            distances = np.abs(rho*np.cos(params[6]) - z*np.sin(params[6]))
            distances[z < -axial_tolerance] = np.inf
            return distances
        if kind == 'Torus':
            return np.abs(np.hypot(rho - params[6], z) - params[7])
        raise ValueError(f'Expected an analytic surface, got {kind}')

    def score(self, kind, params, face_ids, scale_faces=None):
        if kind not in SURFACE_METHODS or not parameters_valid(params):
            return 0.0
        model = self.fitter
        ids = np.asarray(face_ids, dtype=int)
        if not len(ids):
            return 0.0
        points = model.v[np.unique(model.f[ids])]
        scale_ids = ids if scale_faces is None else np.asarray(scale_faces, dtype=int)
        support = model.v[np.unique(model.f[scale_ids])]
        tolerance = _distance_tolerance(support)
        centers, normals = model.f_center[ids], model.f_normal[ids]
        if kind == 'SplineExtrusion':
            distances, _ = surface_residuals(params, points)
            predicted = surface_residuals(params, centers)[1]
            angle = 20
        else:
            distances = self.analytic_distances(kind, params, points, axial_tolerance=tolerance)
            predicted = self.normals_at(kind, params, centers)
            angle = 10 if kind == 'Plane' else 20
        length = np.linalg.norm(predicted, axis=1)
        alignment = np.abs(np.einsum('ij,ij->i', predicted, normals)) / np.maximum(length, 1e-300)
        return float(min(np.mean(distances <= tolerance),
                         np.mean((length > 0) & (alignment >= np.cos(np.deg2rad(angle))))))
