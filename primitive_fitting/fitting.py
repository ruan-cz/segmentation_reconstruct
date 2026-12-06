from collections import OrderedDict
from contextvars import ContextVar
from functools import cached_property, wraps

import numpy as np
from scipy.spatial import cKDTree

from primitive_fitting.geometry_primitive import (
    Cone,
    Cylinder,
    Extrusion,
    Plane,
    Sphere,
    Torus,
    _index_array,
)
from primitive_fitting.primitives_2d import fit_circle as fit_circle_2d
from primitive_fitting.parameters import named_parameters, FittingParameters
from utils.seg_timing import stage


_curved_fit_cache = ContextVar('curved_fit_cache', default=None)


def reuse_curved_fits(function):
    """Share exact curved-support fits between prefixes of one cut hierarchy."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        token = _curved_fit_cache.set(OrderedDict())
        try:
            return function(*args, **kwargs)
        finally:
            _curved_fit_cache.reset(token)
    return wrapper


def _normalized_rows(values):
    values = np.asarray(values, dtype=float)
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    result = np.zeros_like(values)
    valid = lengths[:, 0] > np.finfo(float).tiny
    result[valid] = values[valid] / lengths[valid]
    return result


def estimate_point_normals(points, neighbors=24):
    """Unoriented multi-scale PCA normals; estimates rather than ground truth.

    Select the most planar valid neighborhood among k, 2k and 4k. Larger
    neighborhoods reduce noise on planes; smaller ones preserve curvature.
    """
    if len(points) < 4:
        return np.zeros_like(points)
    if neighbors < 3:
        raise ValueError('neighbors must be at least 3')
    ids = cKDTree(points).query(points, k=min(neighbors * 4, len(points)))[1]
    normals = np.zeros_like(points)
    best = np.full(len(points), np.inf)
    for k in sorted({min(neighbors * factor, len(points)) for factor in (1, 2, 4)}):
        local = points[ids[:, :k]]
        local = local - local.mean(axis=1, keepdims=True)
        values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', local, local))
        valid = values[:, 1] > np.maximum(values[:, 2] * 1e-10, np.finfo(float).tiny)
        score = np.maximum(values[:, 0], 0) / np.maximum(values[:, 1], np.finfo(float).tiny)
        use = valid & (score < best)
        normals[use], best[use] = vectors[use, :, 0], score[use]
    return normals


class PrimitiveFitting:
    """Fit analytic primitives to a mesh face or vertex subset.

    Face-based calls use unique face vertices for geometric residuals and the
    selected face centers/normals for orientation validation. Parameter
    conventions are documented by the corresponding primitive classes.
    """

    def __init__(self, v, f=None, f_normal=None, f_center=None, f_area=None,
                 *, v_normal=None):
        self.v = np.asarray(v, dtype=float)
        if self.v.ndim != 2 or self.v.shape[1] != 3 or not np.isfinite(self.v).all():
            raise ValueError("v must contain finite coordinates with shape (n, 3)")
        faces = np.empty((0, 3), dtype=int) if f is None else np.asarray(f)
        if faces.size == 0:
            faces = np.empty((0, 3), dtype=int)
        elif faces.shape == (3,):
            faces = faces.reshape(1, 3)
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("f must contain integer vertex indices")
        self.f = faces.astype(np.int64, copy=False)
        if self.f.ndim != 2 or self.f.shape[1] != 3:
            raise ValueError("f must have shape (m, 3)")
        if self.f.size and (self.f.min() < 0 or self.f.max() >= len(self.v)):
            raise ValueError("f contains an out-of-range vertex index")
        triangles = self.v[self.f]
        cross = np.cross(triangles[:, 1] - triangles[:, 0],
                         triangles[:, 2] - triangles[:, 0])
        self.f_center = (
            np.mean(triangles, axis=1)
            if f_center is None
            else np.asarray(f_center, dtype=float)
        )
        self.f_area = (
            np.linalg.norm(cross, axis=1) / 2
            if f_area is None
            else np.asarray(f_area, dtype=float)
        )
        self.f_area = np.asarray(self.f_area, dtype=float).reshape(-1)
        self.f_normal = (
            cross
            if f_normal is None
            else np.asarray(f_normal, dtype=float)
        )
        # Accept the natural scalar/vector attributes of a single triangle.
        if len(self.f) == 1:
            self.f_center = self.f_center.reshape(-1, 3)
            self.f_normal = self.f_normal.reshape(-1, 3)
        if self.f_center.shape != (len(self.f), 3):
            raise ValueError("f_center must have shape (m, 3)")
        if self.f_area.shape != (len(self.f),):
            raise ValueError("f_area must have shape (m,)")
        if self.f_normal.shape != (len(self.f), 3):
            raise ValueError("f_normal must have shape (m, 3)")
        for name in ('f_center', 'f_area', 'f_normal'):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} must be finite")
        if np.any(self.f_area < 0):
            raise ValueError("f_area must be non-negative")
        self.f_normal = _normalized_rows(self.f_normal)
        self.f_normal[np.linalg.norm(cross, axis=1) == 0] = 0
        if v_normal is not None:
            vertex_normals = np.asarray(v_normal, dtype=float)
            if vertex_normals.shape != self.v.shape or not np.isfinite(vertex_normals).all():
                raise ValueError("v_normal must be finite with shape (n, 3)")
        elif len(self.f):
            vertex_normals = np.zeros_like(self.v)
            for corner in range(3):
                np.add.at(vertex_normals, self.f[:, corner], cross)
        else:
            vertex_normals = estimate_point_normals(self.v)
        self.v_normal = _normalized_rows(vertex_normals)

    @cached_property
    def _plane(self):
        return Plane(self.v, self.f, self.f_normal, self.f_area, self.f_center)

    def fit_planar(self, f_id, is_v_id=False):
        rate, params = self._plane.fit(f_id, is_v_id)
        return rate, named_parameters('Plane', params)

    def fit_extrusion_direction(self, f_id, is_v_id=False, visualize=False):
        """Normal-only direction hypothesis; not a fitted support surface."""
        extrusion = Extrusion(self.v, self.f, self.f_normal, self.v_normal)
        rate, params = extrusion.fit(f_id, is_v_id, visualize)
        return rate, named_parameters('ExtrusionDirection', params)

    def fit_extrusion(self, f_id, is_v_id=False, visualize=False):
        """Fit an ordered B-spline profile and a straight extrusion direction.

        A direction alone, point clouds without side topology, disconnected
        profiles, or a failed geometric/normal check do not constitute a fit.
        """
        from primitive_fitting.geometry_primitive import _index_array, _distance_tolerance
        from primitive_fitting.spline_extrusion import fit_spline_surface, surface_residuals
        rate, direction = self.fit_extrusion_direction(f_id, is_v_id, visualize)
        failure = FittingParameters(type='SplineExtrusion', valid=False, axis=np.full(3, np.nan))
        if rate <= .9 or is_v_id:
            return 0.0, failure
        ids = _index_array(f_id, len(self.f))
        faces = self.f[ids]
        if not len(faces):
            return 0.0, failure
        vertex_ids, inverse = np.unique(faces, return_inverse=True)
        points = self.v[vertex_ids]
        try:
            params = fit_spline_surface(points, inverse.reshape(-1, 3), direction['axis'])
        except (ValueError, TypeError, np.linalg.LinAlgError):
            return 0.0, failure
        distances, _ = surface_residuals(params, points)
        _, normals = surface_residuals(params, self.f_center[ids])
        alignment = abs(np.einsum('ij,ij->i', normals, self.f_normal[ids]))
        fit_rate = float(min(rate, np.mean(distances <= _distance_tolerance(points)),
                             np.mean(alignment >= np.cos(np.deg2rad(20)))))
        if fit_rate <= .9:
            return 0.0, failure
        return fit_rate, params

    fit_spline_extrusion = fit_extrusion

    @cached_property
    def _cylinder(self):
        return Cylinder(
            self.v,
            self.f,
            self.f_normal,
            self.f_center,
            self.f_area,
            self.v_normal,
        )

    def fit_cylinder(self, f_id, is_v_id=False, visualize=False):
        rate, params = self._cylinder.fit(f_id, is_v_id, visualize=visualize)
        return rate, named_parameters('Cylinder', params)

    def fit_circle(self, points):
        return fit_circle_2d(points)

    @cached_property
    def _sphere(self):
        return Sphere(
            self.v,
            self.f,
            self.f_normal,
            self.f_area,
            self.f_center,
            self.v_normal,
        )

    def fit_sphere(self, f_id, is_v_id=False):
        rate, params = self._sphere.fit(f_id, is_v_id)
        return rate, named_parameters('Sphere', params)

    def _fit_curved_support(self, kind, ids, is_v_id, max_nfev, probe_rate, solve):
        cache = _curved_fit_cache.get()
        if cache is None or is_v_id:
            return solve(ids)
        ids = _index_array(ids, len(self.f))
        if len(ids) > 256:
            return solve(ids)
        faces = self.f[ids]
        key = (
            kind, max_nfev, probe_rate, self.v[np.unique(faces)].tobytes(),
            self.v[faces].tobytes(), self.f_center[ids].tobytes(), self.f_normal[ids].tobytes(),
        )
        if key in cache:
            with stage('fit.cache_hit'):
                cache.move_to_end(key)
                return cache[key]
        result = solve(ids)
        cache[key] = result
        if len(cache) > 512:
            cache.popitem(last=False)
        return result

    @cached_property
    def _cone(self):
        return Cone(self.v, self.f, self.f_normal, self.f_center, self.v_normal)

    def fit_cone(self, f_id, is_v_id=False, *, max_nfev=None, probe_rate=None):
        def solve(ids):
            return self._cone.fit_on_all_points(ids, is_v_id, max_nfev=max_nfev, probe_rate=probe_rate)

        rate, params = self._fit_curved_support('Cone', f_id, is_v_id, max_nfev, probe_rate, solve)
        return rate, named_parameters('Cone', params)

    @cached_property
    def _torus(self):
        return Torus(self.v, self.f, self.f_normal, v_normal=self.v_normal)

    def fit_torus(self, f_id, is_v_id=False, *, max_nfev=None, probe_rate=None):
        def solve(ids):
            return self._torus.fit(ids, is_v_id, max_nfev=max_nfev, probe_rate=probe_rate)

        rate, params = self._fit_curved_support('Torus', f_id, is_v_id, max_nfev, probe_rate, solve)
        return rate, named_parameters('Torus', params)
