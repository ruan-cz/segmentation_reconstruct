"""Spline profile recovery shared by segmentation and CSG (no CSG dependency)."""

from functools import lru_cache

import numpy as np
import scipy.interpolate
import scipy.optimize
from scipy.spatial import cKDTree

from primitive_fitting.parameters import FittingParameters

EPSILON = 1e-9


def _mesh_boundary_loops(mesh):
    """Return ordered vertex loops from a patch mesh boundary."""
    sorted_edges = np.asarray(mesh.edges_sorted, dtype=np.int64)
    if len(sorted_edges) == 0:
        return []
    unique_edges, counts = np.unique(sorted_edges, axis=0, return_counts=True)
    edges = unique_edges[counts == 1]
    if len(edges) == 0:
        return []
    adjacency = {}
    unused = set()
    for first, second in edges:
        edge = tuple(sorted((int(first), int(second))))
        unused.add(edge)
        adjacency.setdefault(int(first), []).append(int(second))
        adjacency.setdefault(int(second), []).append(int(first))
    loops = []
    while unused:
        first_edge = next(iter(unused))
        start, current = first_edge
        loop = [start, current]
        unused.remove(first_edge)
        previous = start
        while current != start:
            choices = [
                vertex
                for vertex in adjacency.get(current, [])
                if tuple(sorted((current, vertex))) in unused
                and vertex != previous
            ]
            if not choices:
                closing = tuple(sorted((current, start)))
                if closing in unused:
                    unused.remove(closing)
                break
            following = choices[0]
            unused.remove(tuple(sorted((current, following))))
            previous, current = current, following
            if current != start:
                loop.append(current)
        if len(loop) >= 4:
            loops.append(np.asarray(mesh.vertices[loop], dtype=float))
    return loops


def _fit_periodic_bspline(profile, sample_count=160):
    """Fit a compact periodic cubic B-spline to one ordered 2-D profile."""
    profile = np.asarray(profile, dtype=float).reshape(-1, 2)
    if len(profile) < 4:
        raise ValueError("a periodic spline profile needs at least four points")
    keep = np.ones(len(profile), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(profile, axis=0), axis=1) > 1e-10
    profile = profile[keep]
    if len(profile) >= 2 and np.linalg.norm(profile[0] - profile[-1]) <= 1e-10:
        profile = profile[:-1]
    if len(profile) < 4:
        raise ValueError("degenerate spline profile")
    scale = max(float(np.linalg.norm(np.ptp(profile, axis=0))), EPSILON)
    degree = min(3, len(profile) - 1)
    smoothing = len(profile) * (2e-3 * scale) ** 2
    knots_and_controls, parameters = scipy.interpolate.splprep(
        [profile[:, 0], profile[:, 1]],
        k=degree,
        s=smoothing,
        per=True,
    )
    knots, controls, degree = knots_and_controls
    controls = np.column_stack(controls)
    sample_parameters = np.linspace(0.0, 1.0, sample_count, endpoint=False)
    sampled = np.column_stack(
        scipy.interpolate.splev(sample_parameters, knots_and_controls)
    )
    fitted = np.column_stack(scipy.interpolate.splev(parameters, knots_and_controls))
    error = float(np.sqrt(np.mean(np.sum((fitted - profile) ** 2, axis=1))) / scale)
    signed_area = 0.5 * np.sum(
        sampled[:, 0] * np.roll(sampled[:, 1], -1)
        - sampled[:, 1] * np.roll(sampled[:, 0], -1)
    )
    if signed_area < 0.0:
        sampled = sampled[::-1]
        sample_parameters = sample_parameters[::-1]
    return {
        "spline_degree": int(degree),
        "spline_knots": np.asarray(knots, dtype=float),
        "spline_control_points": controls,
        "spline_periodic": True,
        "sampled_profile": sampled,
        "spline_sample_parameters": sample_parameters,
        "spline_fit_error": error,
    }


def fit_closed_bspline_with_line(curve_points, normal, offset, sample_count=160):
    """Close an interpolated free curve with one exact, planar-support span."""
    points = np.asarray(curve_points, dtype=float).copy()
    normal = np.asarray(normal, dtype=float)
    points[[0, -1]] -= (points[[0, -1]] @ normal - offset)[:, None] * normal
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > EPSILON]
    points = points[keep]
    if len(points) < 4 or np.linalg.norm(points[0] - points[-1]) <= EPSILON:
        raise ValueError("a straight span needs distinct ends and a cubic free curve")
    x, y = points.T
    area = np.sum(x*np.roll(y, -1) - y*np.roll(x, -1))
    if area < 0:
        points = points[::-1]

    chord = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    u = chord / chord[-1]
    free = scipy.interpolate.make_interp_spline(u, points, k=3)
    controls = free.c.copy()
    # The observed curve is on the inward side of the shared support. Bound
    # the control polygon there too so interpolation cannot overshoot it.
    controls -= np.maximum(controls @ normal - offset, 0.)[:, None] * normal
    start, end = controls[0], controls[-1]
    line_controls = end + np.arange(1, 4)[:, None] * (start-end) / 3.
    line_controls[-1] = start
    # Multiplicity three at the junction makes the two cubic pieces share
    # one endpoint without imposing tangency across a genuine corner.
    knots = np.r_[free.t[:-1], np.full(4, 2.)]
    controls = np.vstack((controls, line_controls))
    spline = scipy.interpolate.BSpline(knots, controls, 3)
    sample_parameters = np.unique(np.r_[np.linspace(0., 1., sample_count), u])
    sampled = spline(sample_parameters)
    error = np.linalg.norm(spline(u) - points) / np.sqrt(len(points))
    return {
        "spline_degree": 3,
        "spline_knots": knots,
        "spline_control_points": controls,
        "spline_periodic": False,
        "spline_straight_span_start": 1.,
        "sampled_profile": sampled,
        "spline_sample_parameters": sample_parameters,
        "spline_fit_error": float(error / np.linalg.norm(np.ptp(points, axis=0))),
    }


def extrusion_parameters(spline, origin, axis, basis, extent):
    """Represent C(u) + t*axis with named curve and surface parameters."""
    axis = np.asarray(axis, dtype=float)
    profile_world = origin + spline['spline_control_points'] @ basis.T
    periodic = bool(spline['spline_periodic'])
    return FittingParameters(
        type='SplineExtrusion', valid=True, axis_point=np.asarray(origin).copy(),
        axis=np.asarray(axis).copy(), basis=np.asarray(basis).copy(),
        extent=np.asarray(extent).copy(), polygon=spline['sampled_profile'].copy(),
        profile_kind='PERIODIC_BSPLINE' if periodic else 'BSPLINE',
        **spline,
        surface_degrees=np.array([spline['spline_degree'], 1], dtype=int),
        surface_knots_u=spline['spline_knots'].copy(),
        surface_knots_v=np.array([0., 0., 1., 1.]),
        surface_control_net=np.stack([profile_world + t*axis for t in extent], axis=1),
        surface_parameterization='S(u,t)=axis_point+basis*C(u)+t*axis',
    )


def _spline_profile_loop(result_lookup, side_ids, cap_ids, origin, axis, basis, extent):
    """Extract the best ordered end profile from caps or side boundaries."""
    height = max(float(np.ptp(extent)), EPSILON)
    axial_tolerance = max(0.03 * height, 1e-8)
    side_points = np.vstack(
        [
            np.asarray(result_lookup[patch_id]["mesh"].vertices, dtype=float)
            for patch_id in side_ids
        ]
    )
    side_span = np.ptp((side_points - origin) @ basis, axis=0)
    options = []
    for patch_id in list(cap_ids) + list(side_ids):
        mesh = result_lookup[patch_id]["mesh"]
        for loop in _mesh_boundary_loops(mesh):
            axial = (loop - origin) @ axis
            nearest_end = min(
                abs(float(np.mean(axial)) - extent[0]),
                abs(float(np.mean(axial)) - extent[1]),
            )
            if np.ptp(axial) > axial_tolerance or nearest_end > axial_tolerance:
                continue
            local = (loop - origin) @ basis
            perimeter = float(
                np.sum(np.linalg.norm(local - np.roll(local, 1, axis=0), axis=1))
            )
            if perimeter <= EPSILON:
                continue
            # The profile loop belongs to the extruded feature, so it cannot
            # be much larger than the side surface itself.  This rejects the
            # boundary loop of a large supporting face (for example the cube
            # face a free-form boss sits on).
            loop_span = np.ptp(local, axis=0)
            consistent = bool(
                np.all(loop_span <= 1.3 * side_span + 0.02 * max(side_span))
            )
            options.append((perimeter, local, consistent))
    if not options:
        return None
    consistent_options = [option for option in options if option[2]]
    pool = consistent_options or options
    return max(pool, key=lambda item: item[0])[1]


def _end_profile(vertices, faces, axis, origin, basis, extent):
    """Recover an open chain or a closed loop on an axial end of a side patch.

    Mesh connectivity supplies the ordering; never sort points by polar angle
    or close an open profile, which would fabricate a surface across a gap.
    Multiple disjoint profiles/holes are not a single supported surface.
    """
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('non-manifold side mesh')
    boundary = edges[counts == 1]
    axial = (vertices-origin) @ axis
    tolerance = max(.03*np.ptp(extent), 100*np.finfo(float).eps*np.max(abs(vertices)))
    for end in extent:
        end_edges = boundary[np.all(abs(axial[boundary]-end) <= tolerance, axis=1)]
        adjacency = {}
        for a, b in end_edges:
            adjacency.setdefault(int(a), []).append(int(b))
            adjacency.setdefault(int(b), []).append(int(a))
        if not adjacency or any(len(neighbors) > 2 for neighbors in adjacency.values()):
            continue
        terminals = sorted(v for v, neighbors in adjacency.items() if len(neighbors) == 1)
        if len(terminals) not in (0, 2):
            continue
        periodic = not terminals
        start = terminals[0] if terminals else min(adjacency)
        ordered, previous, current = [], None, start
        while current not in ordered:
            ordered.append(current)
            choices = [n for n in adjacency[current] if n != previous]
            if not choices:
                break
            previous, current = current, choices[0]
        if len(ordered) != len(adjacency) or len(ordered) < 4:
            continue
        if periodic and current != start:
            continue
        return (vertices[ordered]-origin) @ basis, periodic
    raise ValueError('no single ordered axial-end profile')


def fit_open_bspline(profile, sample_count=160):
    profile = np.asarray(profile, dtype=float)
    scale = max(float(np.linalg.norm(np.ptp(profile, axis=0))), EPSILON)
    keep = np.r_[True, np.linalg.norm(np.diff(profile, axis=0), axis=1) > 1e-10*scale]
    profile = profile[keep]
    if len(profile) < 4:
        raise ValueError('an open cubic profile needs four distinct points')
    tck, u = scipy.interpolate.splprep(profile.T, k=3, s=len(profile)*(2e-3*scale)**2, per=False)
    fitted = np.asarray(scipy.interpolate.splev(u, tck)).T
    sample_parameters = np.linspace(0, 1, sample_count)
    return dict(spline_degree=3, spline_knots=np.asarray(tck[0]),
                spline_control_points=np.asarray(tck[1]).T, spline_periodic=False,
                sampled_profile=np.asarray(scipy.interpolate.splev(sample_parameters, tck)).T,
                spline_sample_parameters=sample_parameters,
                spline_fit_error=float(np.sqrt(np.mean(np.sum((fitted-profile)**2, axis=1)))/scale))


class _PreparedSplineProfile(tuple):
    """Keep the seven-item profile interface with an immutable content key."""
    def __new__(cls, values, signature):
        profile = super().__new__(cls, values)
        profile.signature = signature
        return profile


def _spline_profile_signature(params):
    knots = np.asarray(params['spline_knots'])
    controls = np.asarray(params['spline_control_points'])
    return (int(params['spline_degree']), bool(params['spline_periodic']),
            knots.dtype.str, knots.shape, knots.tobytes(),
            controls.dtype.str, controls.shape, controls.tobytes())


@lru_cache(maxsize=4)
def _prepare_spline_profile(signature):
    degree, periodic, kd, ks, kb, cd, cs, cb = signature
    knots = np.frombuffer(kb, dtype=kd).reshape(ks)
    controls = np.frombuffer(cb, dtype=cd).reshape(cs)
    tck = (knots, controls.T, degree)
    lo, hi = tck[0][tck[2]], tck[0][-tck[2]-1]
    grid = np.linspace(lo, hi, 256, endpoint=not periodic)
    samples = np.asarray(scipy.interpolate.splev(grid, tck)).T
    step = (hi-lo)/255
    grid.flags.writeable = False
    return _PreparedSplineProfile((tck, lo, hi, periodic, grid, cKDTree(samples), step), signature)


def prepare_spline_profile(params):
    """Reuse immutable sampling; changed parameter contents get a new profile."""
    return _prepare_spline_profile(_spline_profile_signature(params))


def _project_spline_point(profile, point, index):
    tck, lo, hi, periodic, grid, _, step = profile
    evaluations = {}
    def evaluate(u, derivative=0):
        if periodic:
            u = lo+(u-lo) % (hi-lo)
        key = (np.float64(u).tobytes(), derivative)
        if key not in evaluations:
            evaluations[key] = np.asarray(scipy.interpolate.splev(u, tck, der=derivative))
        return evaluations[key]
    lower, upper = grid[index]-2*step, grid[index]+2*step
    if not periodic:
        lower, upper = max(lo, lower), min(hi, upper)
    optimum = scipy.optimize.minimize_scalar(
        lambda u: ((evaluate(u)-point)**2).sum(), bounds=(lower, upper),
        method='bounded', options={'xatol': (hi-lo)*1e-11})
    choices = [optimum.x, lower, upper]
    u = min(choices, key=lambda value: ((evaluate(value)-point)**2).sum())
    position, first = evaluate(u), evaluate(u, 1)
    distance = np.linalg.norm(position-point)
    position.flags.writeable = False
    first.flags.writeable = False
    return u, position, distance, first


def _project_spline_points(profile, points, indices, iterations=24):
    """Vectorized local closest points from dense-sample brackets."""
    tck, lo, hi, periodic, grid, _, step = profile
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    indices = np.asarray(indices, dtype=int).reshape(-1)
    left = grid[indices]-2*step
    right = grid[indices]+2*step
    if not periodic:
        left = np.maximum(left, lo)
        right = np.minimum(right, hi)

    def evaluate(parameters, derivative=0):
        parameters = np.asarray(parameters)
        if periodic:
            parameters = lo+(parameters-lo) % (hi-lo)
        return np.asarray(scipy.interpolate.splev(parameters, tck, der=derivative)).T

    ratio = (np.sqrt(5.)-1.)/2.
    first = right-ratio*(right-left)
    second = left+ratio*(right-left)
    first_error = np.sum((evaluate(first)-points)**2, axis=1)
    second_error = np.sum((evaluate(second)-points)**2, axis=1)
    for _ in range(iterations):
        choose_first = first_error <= second_error
        old_first, old_second = first, second
        old_first_error, old_second_error = first_error, second_error
        right = np.where(choose_first, old_second, right)
        left = np.where(choose_first, left, old_first)
        first = np.where(choose_first, right-ratio*(right-left), old_second)
        second = np.where(choose_first, old_first, left+ratio*(right-left))
        first_error = np.where(
            choose_first,
            np.sum((evaluate(first)-points)**2, axis=1),
            old_second_error,
        )
        second_error = np.where(
            choose_first,
            old_first_error,
            np.sum((evaluate(second)-points)**2, axis=1),
        )
    parameters = np.where(first_error <= second_error, first, second)
    positions = evaluate(parameters)
    tangents = evaluate(parameters, 1)
    distances = np.linalg.norm(positions-points, axis=1)
    if periodic:
        parameters = lo+(parameters-lo) % (hi-lo)
    return parameters, positions, distances, tangents


@lru_cache(maxsize=32768)
def _cached_spline_projection(signature, dtype, point_bytes, index):
    point = np.frombuffer(point_bytes, dtype=dtype)
    return _project_spline_point(_prepare_spline_profile(signature), point, index)


def surface_residuals(params, points, with_curvature=False, signed=False, _profile=None):
    """Distances and normals on the fitted supporting extrusion surface."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    local = (points-params['axis_point']) @ params['basis']
    profile = prepare_spline_profile(params) if _profile is None else _profile
    tck, lo, hi, periodic, grid, tree, step = profile
    nearest = tree.query(local)[1]
    tiny = np.finfo(float).tiny
    if len(local) >= 64:
        parameters, positions, distances, profile_tangents = _project_spline_points(
            profile, local, nearest
        )
    else:
        projected = []
        for point, index in zip(local, nearest):
            if isinstance(profile, _PreparedSplineProfile):
                projected.append(_cached_spline_projection(
                    profile.signature, point.dtype.str, point.tobytes(), int(index)))
            else:
                # Honor caller-supplied legacy profile tuples as before.
                projected.append(_project_spline_point(profile, point, index))
        parameters = np.asarray([item[0] for item in projected])
        positions = np.asarray([item[1] for item in projected]).reshape(-1, 2)
        distances = np.asarray([item[2] for item in projected])
        profile_tangents = np.asarray([item[3] for item in projected]).reshape(-1, 2)
    tangents = profile_tangents @ params['basis'].T
    normals = np.cross(tangents, params['axis'])
    lengths = np.linalg.norm(normals, axis=1)
    np.divide(normals, np.maximum(lengths[:, None], tiny), out=normals)
    curvatures = None
    if with_curvature:
        second = np.asarray(scipy.interpolate.splev(parameters, tck, der=2)).T
        numerators = abs(profile_tangents[:, 0]*second[:, 1]
                         - profile_tangents[:, 1]*second[:, 0])
        curvatures = numerators/np.maximum(np.linalg.norm(profile_tangents, axis=1)**3, tiny)
    if signed:
        for i, (point, position, normal) in enumerate(zip(local, positions, normals)):
            sign = np.sign((point-position) @ (params['basis'].T @ normal))
            distances[i] *= sign if sign else 1.
    result = (distances, normals)
    return (*result, curvatures) if with_curvature else result

def fit_spline_surface(vertices, faces, axis):
    """Recover a complete extrusion surface from one connected side patch."""
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    origin = vertices.mean(axis=0)
    axis = np.asarray(axis, dtype=float)/np.linalg.norm(axis)
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    first = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    first /= np.linalg.norm(first)
    basis = np.column_stack((first, np.cross(axis, first)))
    axial = (vertices-origin) @ axis
    extent = np.array([axial.min(), axial.max()])
    if np.ptp(extent) <= np.finfo(float).eps*np.linalg.norm(np.ptp(vertices, axis=0)):
        raise ValueError('degenerate extrusion height')
    profile, periodic = _end_profile(vertices, faces, axis, origin, basis, extent)
    spline = _fit_periodic_bspline(profile) if periodic else fit_open_bspline(profile)
    return extrusion_parameters(spline, origin, axis, basis, extent)

