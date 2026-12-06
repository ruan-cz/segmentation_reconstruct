import numpy as np
from scipy.optimize import least_squares
from functools import wraps
import igl
import meshplot as mp



_EPS = np.finfo(float).eps


def _validated_geometry(vertices, faces):
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError('vertices must be finite with shape (n, 3)')
    faces = np.empty((0, 3), dtype=int) if faces is None else np.asarray(faces)
    if faces.size == 0:
        faces = np.empty((0, 3), dtype=int)
    if faces.shape == (3,):
        faces = faces.reshape(1, 3)
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError('faces must be integer indices with shape (m, 3)')
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('face vertex index out of range')
    return vertices, faces


def _face_rows(values, count):
    values = np.asarray(values, dtype=float)
    if count == 1 and values.shape == (3,):
        values = values.reshape(1, 3)
    if values.shape != (count, 3) or not np.isfinite(values).all():
        raise ValueError('face attributes must be finite with shape (m, 3)')
    return values


def _index_array(ids, size=None):
    if isinstance(ids, np.ndarray):
        result = ids
    else:
        result = np.asarray(list(ids) if not np.isscalar(ids) else [ids])
    result = np.asarray(result)
    if result.ndim == 0:
        result = result.reshape(1)
    if result.ndim != 1:
        raise ValueError('selection must be a scalar or one-dimensional index array')
    if result.dtype == bool:
        if size is None or len(result) != size:
            raise ValueError('boolean selection length must match the indexed array')
        result = np.flatnonzero(result)
    if result.size == 0:
        return np.empty(0, dtype=int)
    if not np.issubdtype(result.dtype, np.integer):
        raise ValueError('selection indices must be integers')
    if np.any(result < 0) or (size is not None and np.any(result >= size)):
        raise ValueError('selection index out of range')
    return np.unique(result.astype(np.int64))


def _selected_points(vertices, faces, ids, is_v_id):
    indices = _index_array(ids, len(vertices) if is_v_id else len(faces))
    if indices.size == 0:
        return np.empty((0, 3), dtype=float), indices
    if is_v_id:
        return np.asarray(vertices[indices], dtype=float), indices
    triangles = vertices[faces[indices]]
    valid = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1) > 0
    indices = indices[valid]
    vertex_ids = np.unique(faces[indices].reshape(-1))
    return np.asarray(vertices[vertex_ids], dtype=float), indices


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= np.finfo(float).tiny:
        return None
    return vector / length


def _unit_rows(vectors):
    vectors = np.asarray(vectors, dtype=float)
    lengths = np.linalg.norm(vectors, axis=1)
    result = np.zeros_like(vectors)
    valid = np.isfinite(lengths) & (lengths > np.finfo(float).tiny)
    result[valid] = vectors[valid] / lengths[valid, None]
    return result, valid


def _characteristic_scale(points):
    if len(points) == 0:
        return 0.0
    return float(np.linalg.norm(np.ptp(points, axis=0)))


def _distance_tolerance(points, relative=1e-2):
    scale = _characteristic_scale(points)
    coordinate_scale = max(float(np.max(np.abs(points))) if len(points) else 0.0,
                           scale, np.finfo(float).tiny)
    return max(relative * scale, 100.0 * _EPS * coordinate_scale)


def _failure(size):
    return 0.0, np.full(size, np.nan)


def _local_points(points):
    origin = np.mean(points, axis=0)
    scale = _characteristic_scale(points)
    return (points - origin) / scale, origin, scale


def _optimization_sample(points, limit=384):
    if len(points) <= limit:
        return points
    ids = np.sort(np.random.default_rng(0).choice(len(points), limit, replace=False))
    return points[ids]


class _UnsupportedStart(Exception):
    pass


def _screened_least_squares(residual, initial, assess, probe_rate, budget, *, jac, **options):
    """Stop a low-support start; let a promising solve continue without restarting."""
    probe_budget = 24
    if probe_rate is None or budget <= probe_budget:
        return least_squares(residual, initial, jac=jac, max_nfev=budget, **options)
    evaluations = 0
    accepted = initial

    @wraps(jac)
    def remember(parameters):
        nonlocal accepted
        accepted = parameters.copy()
        return jac(parameters)

    @wraps(residual)
    def probe(parameters):
        nonlocal evaluations
        evaluations += 1
        if evaluations == probe_budget + 1:
            assessment = assess(accepted)
            if assessment is None or not assessment[0][0] >= probe_rate:
                raise _UnsupportedStart
        return residual(parameters)

    try:
        return least_squares(probe, initial, jac=remember, max_nfev=budget, **options)
    except _UnsupportedStart:
        return None


def _normal_rate(predicted, measured, angle=20.0, exclude=None):
    predicted, valid_p = _unit_rows(predicted)
    measured, valid_m = _unit_rows(measured)
    keep = np.ones(len(predicted), dtype=bool) if exclude is None else ~exclude
    if not np.any(keep):
        return 0.0
    alignment = np.abs(np.einsum('ij,ij->i', predicted, measured))
    return float(np.mean((valid_p & valid_m & (alignment >= np.cos(np.deg2rad(angle))))[keep]))



def vector_same_direction(v1, v2):
    v1 = _unit(v1)
    v2 = _unit(v2)
    if v1 is None or v2 is None:
        return False
    return np.linalg.norm(np.cross(v1, v2)) < 1e-2
    

def is_plane_same(plane1, plane2):
    plane1 = np.asarray(plane1, dtype=float).reshape(-1)
    plane2 = np.asarray(plane2, dtype=float).reshape(-1)
    if plane1.size != 4 or plane2.size != 4:
        return False
    norm1 = np.linalg.norm(plane1[:3])
    norm2 = np.linalg.norm(plane2[:3])
    if norm1 <= _EPS or norm2 <= _EPS:
        return False
    normalized1 = plane1 / norm1
    normalized2 = plane2 / norm2
    if np.dot(normalized1[:3], normalized2[:3]) < 0:
        normalized2 = -normalized2
    return np.allclose(normalized1, normalized2, rtol=1e-3, atol=1e-6)



def is_cylinder_same(cylinder1, cylinder2):
    cylinder1 = np.asarray(cylinder1, dtype=float).reshape(-1)
    cylinder2 = np.asarray(cylinder2, dtype=float).reshape(-1)
    if cylinder1.size != 7 or cylinder2.size != 7:
        return False
    c1, axis1, r1 = cylinder1[:3], _unit(cylinder1[3:6]), cylinder1[6]
    c2, axis2, r2 = cylinder2[:3], _unit(cylinder2[3:6]), cylinder2[6]
    if axis1 is None or axis2 is None or r1 <= 0 or r2 <= 0:
        return False
    if not np.isclose(r1, r2, rtol=1e-2, atol=1e-8):
        return False
    if np.linalg.norm(np.cross(axis1, axis2)) >= 1e-2:
        return False
    axis_distance = np.linalg.norm(np.cross(c2 - c1, axis1))
    return axis_distance <= 1e-2 * max(r1, r2)


class Plane:
    def __init__(self, v, f, f_normal, f_area, f_center):
        self.v, self.f = _validated_geometry(v, f)
        self.f_normal = _face_rows(f_normal, len(self.f))
        self.f_area = f_area
        self.f_center = _face_rows(f_center, len(self.f))
        
        self.threshold = 1e-2
        
    def fit(self, id, is_v_id):
        points, indices = _selected_points(self.v, self.f, id, is_v_id)
        if len(points) < 3:
            return _failure(4)

        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        _, singular_values, vh = np.linalg.svd(centered_points, full_matrices=False)
        if len(singular_values) < 2 or singular_values[1] <= 1e-10 * singular_values[0]:
            return _failure(4)
        normal = _unit(vh[-1])
        if normal is None:
            return _failure(4)

        d = -float(np.dot(normal, centroid))
        params = np.r_[normal, d]
        distances = np.abs(centered_points @ normal)
        tolerance = _distance_tolerance(points, self.threshold)
        fit_rate = float(np.mean(distances <= tolerance))
        if not is_v_id:
            normal_rate = _normal_rate(np.tile(normal, (len(indices), 1)),
                                       self.f_normal[indices], angle=10.0)
            fit_rate = min(fit_rate, normal_rate)
        return fit_rate, params

    


class Sphere:
    """Sphere parameters are ``[cx, cy, cz, radius]``."""

    def __init__(self, v, f, f_normal, f_area, f_center, v_normal=None):
        self.v, self.f = _validated_geometry(v, f)
        self.f_normal = _face_rows(f_normal, len(self.f))
        self.f_area = f_area
        self.f_center = _face_rows(f_center, len(self.f))
        self.v_normal = (
            igl.per_vertex_normals(self.v, self.f)
            if v_normal is None
            else np.asarray(v_normal, dtype=float)
        )
        
        self.threshold = 1e-2
        self.normal_angle = np.deg2rad(20.0)

    def fit(self, id, is_v_id):
        points, indices = _selected_points(self.v, self.f, id, is_v_id)
        if len(points) < 4 or _characteristic_scale(points) <= np.finfo(float).tiny:
            return _failure(4)
        local, origin, scale = _local_points(points)
        design = np.c_[2.0 * local, np.ones(len(local))]
        solution, _, rank, _ = np.linalg.lstsq(design, np.sum(local * local, axis=1), rcond=None)
        if rank < 4:
            return _failure(4)
        radius_squared = solution[3] + np.dot(solution[:3], solution[:3])
        if radius_squared <= 0 or not np.isfinite(radius_squared):
            return _failure(4)
        initial = np.r_[solution[:3], np.sqrt(radius_squared)]
        if initial[3] > 100:
            return _failure(4)
        sample = _optimization_sample(local)
        def residual(params):
            return np.linalg.norm(sample - params[:3], axis=1) - params[3]
        def jacobian(params):
            relative = sample - params[:3]
            length = np.linalg.norm(relative, axis=1)
            directions = relative / np.maximum(length[:, None], np.finfo(float).tiny)
            return np.column_stack((-directions, -np.ones(len(sample))))
        result = least_squares(residual, initial, jac=jacobian,
                               bounds=(np.r_[[-200.] * 3, 1e-10], np.r_[[200.] * 3, 100.]),
                               loss='soft_l1', f_scale=self.threshold, max_nfev=300)
        if not result.success or not np.isfinite(result.x).all():
            return _failure(4)
        params = np.r_[origin + result.x[:3] * scale, result.x[3] * scale]
        errors = np.abs(np.linalg.norm(local - result.x[:3], axis=1) - result.x[3])
        rate = float(np.mean(errors <= self.threshold))
        samples = points if is_v_id else self.f_center[indices]
        normals = self.v_normal[indices] if is_v_id else self.f_normal[indices]
        rate = min(rate, _normal_rate(samples - params[:3], normals))
        return rate, params

    def optmize_fit(self, id, is_v_id):
        """Backward-compatible alias for the historical misspelled API."""
        return self.fit(id, is_v_id)
            
                
class Extrusion:
    def __init__(self, v, f, f_normal=None, v_normal=None):
        self.v, self.f = _validated_geometry(v, f)
        self.v_normal = (
            igl.per_vertex_normals(self.v, self.f)
            if v_normal is None
            else np.asarray(v_normal, dtype=float)
        )
        self.f_normal = (
            igl.per_face_normals(self.v, self.f, np.array([1.0, 0.0, 0.0]))
            if f_normal is None
            else _face_rows(f_normal, len(self.f))
        )
    
        self.threshold_normal_planar = 5 * 1e-2


    def fit_normal_to_plane(self, normals):
        normals, valid = _unit_rows(normals)
        if np.sum(valid) < 2:
            return _failure(4)
        # Extrusion normals occupy a great circle: n.dot(axis) == 0.
        # An affine plane also accepts the small circle of cone normals.
        # Only the two-normal case needs a full 3-D nullspace. For large patches,
        # full_matrices=True otherwise allocates an unnecessary N-by-N matrix.
        _, singular_values, vh = np.linalg.svd(normals[valid], full_matrices=np.sum(valid) < 3)
        if len(singular_values) < 2 or singular_values[1] <= 1e-8 * singular_values[0]:
            return _failure(4)
        plane_normal = _unit(vh[-1])
        if plane_normal is None:
            return _failure(4)

        param = np.r_[plane_normal, 0.0]
        distances = np.abs(normals @ plane_normal)
        fit_rate = float(np.mean(valid & (distances <= self.threshold_normal_planar)))
        return fit_rate, param
    
    def fit(self, id, is_v_id, visualize=False):
        _, indices = _selected_points(self.v, self.f, id, is_v_id)
        if indices.size == 0:
            return _failure(3)
        if is_v_id:
            normals = self.v_normal[indices]
        else:
            normals = self.f_normal[indices]
        
        # normals on same plane on Gauss sphere
        normal_plane_rate, normal_plane_param = self.fit_normal_to_plane(normals)
        if normal_plane_rate <= 0.9 or not np.all(np.isfinite(normal_plane_param)):
            return _failure(3)
        
        return normal_plane_rate, normal_plane_param[:3]





class Cone:
    """Cone parameters are ``[apex, unit_axis, half_angle]``."""

    def __init__(self, v, f, f_normal=None, f_center=None, v_normal=None):
        self.v, self.f = _validated_geometry(v, f)
        self.v_normal = (
            igl.per_vertex_normals(self.v, self.f)
            if v_normal is None
            else np.asarray(v_normal, dtype=float)
        )
        self.f_normal = (
            igl.per_face_normals(self.v, self.f, np.array([1.0, 0.0, 0.0]))
            if f_normal is None
            else _face_rows(f_normal, len(self.f))
        )
        self.f_center = (
            np.mean(self.v[self.f], axis=1)
            if f_center is None
            else _face_rows(f_center, len(self.f))
        )

        self.threshold = 1e-2
        self.normal_angle = np.deg2rad(20.0)

    def point_to_cone(self, point, p, axis, theta):
        return float(self._cone_distances(np.asarray(point).reshape(1, 3), p, axis, theta)[0])

    @staticmethod
    def _cone_distances(points, apex, axis, theta):
        axis = _unit(axis)
        if axis is None or not 0 < theta < np.pi / 2:
            raise ValueError('Expected a nonzero cone axis and 0 < half-angle < pi/2')
        q = np.asarray(points) - np.asarray(apex)
        axial = q @ axis
        radial = np.linalg.norm(q - np.outer(axial, axis), axis=1)
        along_ray = radial * np.sin(theta) + axial * np.cos(theta)
        distance = np.abs(radial * np.cos(theta) - axial * np.sin(theta))
        behind = along_ray < 0
        distance[behind] = np.linalg.norm(q[behind], axis=1)
        return distance

    def points_to_cone(self, points, p, axis, theta):
        distances = self._cone_distances(points, p, axis, theta)
        return float(np.dot(distances, distances))

    def objective_function(self, params, points, apex):
        # Do not normalize a slice in place: optimizer inputs are read-only here.
        return self.points_to_cone(points, apex, params[:3], params[3])

    def fit_on_all_points(self, id, is_v_id, visualize=False, *, max_nfev=None, probe_rate=None):
        points, indices = _selected_points(self.v, self.f, id, is_v_id)
        if len(points) < 6 or _characteristic_scale(points) <= np.finfo(float).tiny:
            return _failure(7)
        local, origin, scale = _local_points(points)
        _, singular, pca_axes = np.linalg.svd(local, full_matrices=False)
        if singular[-1] <= 1e-6 * singular[0]:
            return _failure(7)
        tangent_points = points if is_v_id else self.f_center[indices]
        tangent_normals = self.v_normal[indices] if is_v_id else self.f_normal[indices]
        normals, valid = _unit_rows(tangent_normals)
        if np.sum(valid) < 3:
            return _failure(7)
        offsets = np.einsum('ij,ij->i', normals[valid], (tangent_points[valid] - origin) / scale)
        apex, _, rank, normal_singular = np.linalg.lstsq(normals[valid], offsets, rcond=None)
        if (normal_singular[-1] <= 1e-6 * normal_singular[0]
                or (np.linalg.norm(apex) >= 100
                    and normal_singular[-1] <= .03 * normal_singular[1])):
            # A great circle of normals identifies an extrusion/cylinder,
            # rather than a finite cone with an apex receding to infinity.
            return _failure(7)
        starts = []
        if rank == 3 and np.linalg.norm(apex) < 100:
            rays, valid_rays = _unit_rows(local - apex)
            if np.sum(valid_rays) >= 3:
                directions = rays[valid_rays]
                _, _, axes = np.linalg.svd(directions - directions.mean(axis=0), full_matrices=False)
                axis = axes[-1]
                if np.median(directions @ axis) < 0:
                    axis = -axis
                theta = np.median(np.arccos(np.clip(directions @ axis, -1, 1)))
                if np.deg2rad(.1) < theta < np.deg2rad(89):
                    starts.append(np.r_[apex, axis, theta])
        # Additional geometric starts avoid relying on noisy tangent-plane intersections.
        for axis in pca_axes:
            basis = Cylinder._basis(axis)
            center, _ = Cylinder._fit_circle(local @ basis)
            if center is None:
                continue
            center = basis @ center
            axial = (local - center) @ axis
            rho = np.linalg.norm(local - center - np.outer(axial, axis), axis=1)
            slope, intercept = np.linalg.lstsq(np.c_[axial, np.ones(len(axial))], rho, rcond=None)[0]
            if abs(slope) < np.tan(np.deg2rad(.1)):
                continue
            a = center - axis * intercept / slope
            theta = np.arctan(abs(slope))
            if np.linalg.norm(a) < 100 and theta < np.deg2rad(89):
                starts.append(np.r_[a, axis * np.sign(slope), theta])
        sample = _optimization_sample(local)
        def residual(params):
            axis = _unit(params[3:6])
            q = sample - params[:3]
            axial = q @ axis
            radial = np.linalg.norm(q - np.outer(axial, axis), axis=1)
            geometric = radial * np.cos(params[6]) - axial * np.sin(params[6])
            # Points behind the apex cannot belong to the forward cone sheet.
            return np.r_[geometric, np.minimum(axial, 0), np.linalg.norm(params[3:6]) - 1]
        def jacobian(params):
            length = np.linalg.norm(params[3:6]);axis = params[3:6] / length
            q = sample - params[:3];axial = q @ axis
            radial_v = q - np.outer(axial, axis)
            radius = np.linalg.norm(radial_v, axis=1)
            radial = radial_v / np.maximum(radius[:, None], 1e-15)
            c, t = np.cos(params[6]), np.sin(params[6])
            jac = np.zeros((2 * len(sample) + 1, 7))
            jac[:len(sample), :3] = -c * radial + t * axis
            jac[:len(sample), 3:6] = (-c * axial[:, None] * radial - t * radial_v) / length
            jac[:len(sample), 6] = -radius * t - axial * c
            behind = axial < 0
            jac[len(sample):-1, :3] = -behind[:, None].astype(float) * axis
            jac[len(sample):-1, 3:6] = behind[:, None] * radial_v / length
            jac[-1, 3:6] = axis
            return jac
        def assess(parameters):
            if not np.isfinite(parameters).all():
                return None
            axis = _unit(parameters[3:6])
            theta = parameters[6]
            if axis is None or theta <= np.deg2rad(.1001) or theta >= np.deg2rad(88.9999):
                return None
            q = local - parameters[:3];axial = q @ axis
            rho = np.linalg.norm(q - np.outer(axial, axis), axis=1)
            errors = np.abs(rho * np.cos(theta) - axial * np.sin(theta))
            rate = float(np.mean((errors <= self.threshold) & (axial >= -self.threshold)))
            world_apex = origin + parameters[:3] * scale
            qn = tangent_points - world_apex
            radial_v = qn - np.outer(qn @ axis, axis)
            radial, _ = _unit_rows(radial_v)
            predicted = radial * np.cos(theta) - axis * np.sin(theta)
            # The cone normal is undefined at the apex; do not penalize that vertex.
            apex_vertex = np.linalg.norm(qn, axis=1) <= self.threshold * scale
            rate = min(rate, _normal_rate(predicted, tangent_normals, exclude=apex_vertex))
            return (rate, -float(np.mean(errors ** 2))), np.r_[world_apex, axis, theta], np.max(errors)

        best = None
        starts.sort(key=lambda x: float(np.mean(residual(x) ** 2)))
        for initial in starts[:3]:
            result = _screened_least_squares(
                residual, initial, assess, probe_rate, 400 if max_nfev is None else max_nfev,
                jac=jacobian, loss='soft_l1', f_scale=self.threshold,
                bounds=(np.r_[[-200.] * 3, [-np.inf] * 3, np.deg2rad(.1)],
                        np.r_[[200.] * 3, [np.inf] * 3, np.deg2rad(89)]),
            )
            if result is None or not (result.success or (max_nfev is not None and result.status == 0)):
                continue
            assessment = assess(result.x)
            if assessment is None:
                continue
            score, geometric_parameters, max_error = assessment
            if best is None or score > best[0]:
                best = (score, geometric_parameters)
            if score[0] == 1 and max_error < 1e-9:
                break
        return _failure(7) if best is None else (best[0][0], best[1])

    def get_cone_param_single(self, points, normals):
        points, normals = np.asarray(points), np.asarray(normals)
        if points.shape != (3, 3) or normals.shape != (3, 3):
            raise ValueError('Expected three points and three tangent normals')
        if np.linalg.matrix_rank(normals) < 3:
            return None, None, None
        apex = np.linalg.solve(normals, np.einsum('ij,ij->i', normals, points))
        rays, valid = _unit_rows(points - apex)
        if not valid.all():
            return None, None, None
        axis = _unit(np.cross(rays[1] - rays[0], rays[2] - rays[0]))
        if axis is None:
            return None, None, None
        if np.mean(rays @ axis) < 0:
            axis = -axis
        theta = float(np.arccos(np.clip(np.mean(rays @ axis), -1, 1)))
        if not 0 < theta < np.pi / 2:
            return None, None, None
        return apex, axis, theta

    def fit_optimization(self, id, is_v_id, visualize=False):
        """Backward-compatible entry point using the robust cone fitter."""
        return self.fit_on_all_points(id, is_v_id, visualize=visualize)

    def fit(self, id, is_v_id):
        return self.fit_on_all_points(id, is_v_id)
                


class Torus:
    """Least-squares torus fitting for a 3-D point set.

    Parameters are returned as ``[cx, cy, cz, ax, ay, az, R, r]`` where the
    axis is unit length, ``R`` is the major radius and ``r`` the minor radius.
    """

    def __init__(self, v, f=None, f_normal=None, threshold=None, *, v_normal=None):
        self.v, self.f = _validated_geometry(v, f)
        self.f_normal, self.v_normal = f_normal, v_normal
        if threshold is not None and (not np.isfinite(threshold) or threshold <= 0):
            raise ValueError('threshold must be a positive distance')
        self.threshold = threshold

    def fit(self, id=None, is_v_id=True, *, max_nfev=None, probe_rate=None):
        if id is None:
            id, is_v_id = np.arange(len(self.v)), True
        points, indices = _selected_points(self.v, self.f, id, is_v_id)
        if len(points) < 9 or _characteristic_scale(points) <= np.finfo(float).tiny:
            return _failure(8)
        local, origin, scale = _local_points(points)
        _, singular, axes = np.linalg.svd(local, full_matrices=False)
        if singular[-1] <= 1e-6 * singular[0]:
            return _failure(8)
        normals = self.v_normal if is_v_id else self.f_normal
        normals = None if normals is None else np.asarray(normals)[indices]
        normal_points = points if is_v_id else np.mean(self.v[self.f[indices]], axis=1)
        tolerance = .01 if self.threshold is None else self.threshold / scale
        sample = _optimization_sample(local)
        starts = []
        for axis in axes:
            z = local @ axis
            rho = np.linalg.norm(local - np.outer(z, axis), axis=1)
            # The meridian of a torus is a circle in (rho, z).
            center2, minor = Cylinder._fit_circle(np.c_[rho, z])
            if center2 is None:
                continue
            major = abs(center2[0])
            if major < 1e-4 or minor < 1e-4 or major > 100 or minor > 100:
                continue
            starts.append(np.r_[axis * center2[1], axis, major, minor])
        def residual(params):
            axis = _unit(params[3:6]);q = sample - params[:3]
            z = q @ axis;radial = q - np.outer(z, axis)
            rho = np.linalg.norm(radial, axis=1)
            return np.r_[np.hypot(rho - params[6], z) - params[7],
                         np.linalg.norm(params[3:6]) - 1,
                         max(params[7] - params[6], 0)]
        def jacobian(params):
            length = np.linalg.norm(params[3:6])
            axis = params[3:6] / length
            q = sample - params[:3]
            z = q @ axis
            radial = q - np.outer(z, axis)
            rho = np.linalg.norm(radial, axis=1)
            unit = radial / np.maximum(rho[:, None], 1e-15)
            meridian = np.hypot(rho - params[6], z)
            meridian = np.maximum(meridian, 1e-15)
            a = (rho - params[6]) / meridian
            b = z / meridian
            jac = np.zeros((len(sample) + 2, 8))
            jac[:-2, :3] = -a[:, None] * unit - b[:, None] * axis
            jac[:-2, 3:6] = (b * params[6])[:, None] * unit / length
            jac[:-2, 6] = -a
            jac[:-2, 7] = -1
            jac[-2, 3:6] = axis
            if params[7] > params[6]:
                jac[-1, 6:8] = [-1, 1]
            return jac
        def assess(parameters):
            if not np.isfinite(parameters).all():
                return None
            axis = _unit(parameters[3:6])
            major, minor = parameters[6:8]
            if axis is None or minor >= major or major < 1e-3 or max(major, minor) >= 99.99:
                return None
            q = local - parameters[:3];z = q @ axis
            rho = np.linalg.norm(q - np.outer(z, axis), axis=1)
            errors = np.abs(np.hypot(rho - major, z) - minor)
            rate = float(np.mean(errors <= tolerance))
            world_center = origin + parameters[:3] * scale
            if normals is not None:
                qn = normal_points - world_center;zn = qn @ axis
                radial, _ = _unit_rows(qn - np.outer(zn, axis))
                predicted = qn - radial * (major * scale)
                rate = min(rate, _normal_rate(predicted, normals))
            return (rate, -float(np.mean(errors ** 2))), np.r_[world_center, axis, major * scale, minor * scale], np.max(errors)

        best = None
        for initial in starts:
            result = _screened_least_squares(
                residual, initial, assess, probe_rate, 400 if max_nfev is None else max_nfev,
                jac=jacobian, loss='soft_l1', f_scale=tolerance,
                bounds=(np.r_[[-200.] * 3, [-np.inf] * 3, 1e-5, 1e-5],
                        np.r_[[200.] * 3, [np.inf] * 3, 100., 100.]),
            )
            if result is None or not (result.success or (max_nfev is not None and result.status == 0)):
                continue
            assessment = assess(result.x)
            if assessment is None:
                continue
            score, geometric_parameters, max_error = assessment
            if best is None or score > best[0]:
                best = (score, geometric_parameters)
            if score[0] == 1 and max_error < 1e-9:
                break
        return _failure(8) if best is None else (best[0][0], best[1])



class Cylinder:
    """Cylinder parameters are ``[axis_point, unit_axis, radius]``.

    ``axis_point`` is the point on the fitted axis closest to the coordinate
    origin. Candidate axes come from both surface normals and point PCA; each
    candidate is scored using radial distance and normal consistency.
    """

    def __init__(
        self,
        v,
        f,
        f_normal=None,
        f_center=None,
        f_area=None,
        v_normal=None,
    ):
        self.v, self.f = _validated_geometry(v, f)
        self.f_center = (
            np.mean(self.v[self.f], axis=1)
            if f_center is None
            else _face_rows(f_center, len(self.f))
        )
        self.f_area = (
            igl.doublearea(self.v, self.f) / 2
            if f_area is None
            else np.asarray(f_area, dtype=float)
        )
        self.f_normal = (
            igl.per_face_normals(self.v, self.f, np.array([1.0, 0.0, 0.0]))
            if f_normal is None
            else _face_rows(f_normal, len(self.f))
        )
        self.v_normal = (
            igl.per_vertex_normals(self.v, self.f)
            if v_normal is None
            else np.asarray(v_normal, dtype=float)
        )
        self.threshold = 1e-2
        self.normal_angle = np.deg2rad(20.0)

    @staticmethod
    def _basis(axis):
        reference = np.eye(3)[np.argmin(np.abs(axis))]
        u = _unit(reference - np.dot(reference, axis) * axis)
        if u is None:
            return None
        return np.column_stack((u, np.cross(axis, u)))

    @staticmethod
    def _fit_circle(points):
        if len(points) < 3:
            return None, None
        design = np.c_[2 * points, np.ones(len(points))]
        solution, _, rank, _ = np.linalg.lstsq(design, np.sum(points * points, axis=1), rcond=None)
        radius2 = solution[2] + np.dot(solution[:2], solution[:2])
        if rank < 3 or radius2 <= 0 or not np.isfinite(radius2):
            return None, None
        return solution[:2], np.sqrt(radius2)

    def fit(self, id, is_v_id, visualize=False):
        points, indices = _selected_points(self.v, self.f, id, is_v_id)
        if len(points) < 5 or _characteristic_scale(points) <= np.finfo(float).tiny:
            return _failure(7)
        local, origin, scale = _local_points(points)
        _, singular, vh = np.linalg.svd(local, full_matrices=False)
        if singular[-1] <= 1e-6 * singular[0]:
            return _failure(7)
        samples = points if is_v_id else self.f_center[indices]
        normals = self.v_normal[indices] if is_v_id else self.f_normal[indices]
        measured, valid = _unit_rows(normals)
        candidates = list(vh)
        if np.sum(valid) >= 2:
            eigenvalues, eigenvectors = np.linalg.eigh(measured[valid].T @ measured[valid])
            if eigenvalues[1] <= 1e-10 * eigenvalues[-1]:
                return _failure(7)
            candidates.insert(0, eigenvectors[:, 0])
        sample = _optimization_sample(local)
        starts = []
        for axis in candidates:
            axis = _unit(axis)
            basis = self._basis(axis)
            center, radius = self._fit_circle(local @ basis)
            if center is None or radius > 100:
                continue
            c = basis @ center
            q = sample - c
            rho = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)
            starts.append((np.mean((rho - radius) ** 2), np.r_[c, axis, radius]))
        def residual(params):
            axis = _unit(params[3:6])
            q = sample - params[:3]
            rho = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)
            return np.r_[rho - params[6], np.linalg.norm(params[3:6]) - 1,
                         np.dot(params[:3], axis)]
        def jacobian(params):
            length = np.linalg.norm(params[3:6])
            axis = params[3:6] / length
            q = sample - params[:3]
            axial = q @ axis
            radial = q - np.outer(axial, axis)
            radial = radial / np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-15)
            jac = np.zeros((len(sample) + 2, 7))
            jac[:-2, :3] = -radial
            jac[:-2, 3:6] = -axial[:, None] * radial / length
            jac[:-2, 6] = -1
            jac[-2, 3:6] = axis
            jac[-1, :3] = axis
            jac[-1, 3:6] = (params[:3] - np.dot(params[:3], axis) * axis) / length
            return jac
        best = None
        for _, initial in sorted(starts, key=lambda item: item[0])[:2]:
            result = least_squares(residual, initial, jac=jacobian,
                                   bounds=(np.r_[[-200.] * 3, [-np.inf] * 3, 1e-10],
                                           np.r_[[200.] * 3, [np.inf] * 3, 100.]),
                                   loss='soft_l1', f_scale=self.threshold, max_nfev=300)
            if not result.success or not np.isfinite(result.x).all():
                continue
            axis = _unit(result.x[3:6])
            c = result.x[:3] - np.dot(result.x[:3], axis) * axis
            world_c = origin + c * scale
            world_c -= np.dot(world_c, axis) * axis
            radius = result.x[6] * scale
            q = local - c
            rho = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)
            errors = np.abs(rho - result.x[6])
            qn = samples - world_c
            predicted = qn - np.outer(qn @ axis, axis)
            rate = min(float(np.mean(errors <= self.threshold)), _normal_rate(predicted, normals))
            score = (rate, -float(np.mean(errors ** 2)))
            if best is None or score > best[0]:
                best = (score, np.r_[world_c, axis, radius])
            if rate == 1 and np.max(errors) < 1e-9:
                break
        if best is None:
            return _failure(7)
        rate, params = best[0][0], best[1]
        if visualize:
            plot = mp.plot(self.v, self.f[indices] if not is_v_id else self.f,
                           shading={'wireframe': True})
            plot.add_lines(np.array([params[:3] - params[3:6] * scale]),
                           np.array([params[:3] + params[3:6] * scale]),
                           shading={'line_color': 'red', 'line_width': 3})
        return rate, params


def plane_eigen_fitting(X):
    centroid = np.mean(X, axis=0)
    X_centered = X - centroid
    cov_matrix = np.cov(X_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    normal = eigenvectors[:, np.argmin(eigenvalues)]
    
    a, b, c = normal
    d = -np.dot(normal, centroid)
    
    errors = np.mean(
        np.abs(
            a*X[:,0] + b*X[:,1] + c*X[:,2] + d 
        )
    )
    print(errors)
    
    rho = d
    phi = np.arccos(c)
    theta = np.arctan2(b, a)
    
    return np.array([[rho, theta, phi]]), 0
    


def plane_HT0_search(X):    
    rho_init = np.max(np.linalg.norm(X, axis=1))
    
    rho_range = np.linspace(0, rho_init, 50)
    theta_range = np.deg2rad(np.arange(0, 359, 1))
    phi_range = np.deg2rad(np.arange(0, 181, 1))
    
    H = np.zeros((rho_range.shape[0], theta_range.shape[0], phi_range.shape[0]))
    threshold = rho_init / 200
    
    for i, rho in enumerate(rho_range):
        for j, theta in enumerate(theta_range):
            sin_theta = np.sin(theta)
            cos_theta = np.cos(theta)
            for k, phi in enumerate(phi_range):
                sin_phi = np.sin(phi)
                cos_phi = np.cos(phi)

                errors = np.abs(
                    rho - X[:,0] * cos_theta * sin_phi - X[:,1] * sin_theta * sin_phi - X[:,2] * cos_phi
                )
                H[i, j, k] = np.sum(errors < threshold)

    max_coord = np.max(H)
    coords = np.argwhere(H == max_coord)
    
    result = []
    for idx in coords:
        result.append([rho_range[idx[0]], theta_range[idx[1]], phi_range[idx[2]]])

    return np.array(result), max_coord



class PointFittting:
    def __init__(self, v, f, f_center, f_area, f_normal):
        self.v = v
        self.f = f
        self.f_center = f_center
        self.f_area = f_area
        self.f_normal = f_normal
        
        


r'''
    params \in R^10
'''
class QuadricSurface:
    def __init__(self):
        pass
    
    def fit(self, points):
        
        M = np.zeros((10, 10))
        N = np.zeros((10, 10))
        _lambda = 0.1
        
        for p in points:
            x, y, z = p
            l = np.array([
                x**2, y**2, z**2, x*y, y*z, z*x, x, y, z, 1
            ])
            l_x = np.array([
                2*x, 0, 0, y, 0, z, 1, 0, 0, 0
            ])
            l_y = np.array([
                0, 2*y, 0, x, z, 0, 0, 1, 0, 0
            ])
            l_z = np.array([
                0, 0, 2*z, 0, y, x, 0, 0, 1, 0
            ])
            
            M += l * l.T
            N += l_x * l_x.T + l_y * l_y.T + l_z * l_z.T
            
        
        # compute eigenvector of min eigenvalue of M-lambda * N
        MAT = M - _lambda * N
        eigenvalues, eigenvectors = np.linalg.eigh(MAT)
        params = eigenvectors[:, np.argmin(eigenvalues)]
        
        return params
