"""Named fitting contracts and reusable extrusion support geometry."""

import json
import numpy as np
import pytest

pytest.importorskip('openmesh')
import trimesh
from scipy.spatial.transform import Rotation

from primitive_fitting.fitting import PrimitiveFitting
from primitive_fitting.parameters import FIELDS, FittingParameters, named_parameters
from primitive_fitting.spline_extrusion import surface_residuals
from patch_segment.surface_fitting import SurfaceFitter
from patch_graph.patch_mesh import PatchMesh, BorderType
from patch_segment.boundary_optimization import _data


def freeform_side(closed=True, scale=1., rotated=False):
    count = 48
    angle = np.linspace(0., 2*np.pi if closed else 1.6*np.pi, count, endpoint=not closed)
    radius = 1.+.22*np.cos(3*angle)
    profile = np.c_[radius*np.cos(angle), .75*radius*np.sin(angle)]
    vertices = np.vstack([np.c_[profile, np.full(count, height)] for height in (0., 1., 2.)])
    faces = []
    for level in range(2):
        for index in range(count if closed else count-1):
            next_index = (index+1) % count
            a, b = level*count+index, level*count+next_index
            faces.extend([[a, b, b+count], [a, b+count, a+count]])
    if rotated:
        rotation = Rotation.from_euler('xyz', [23., -37., 51.], degrees=True).as_matrix()
        vertices = vertices @ rotation.T + np.array([3., -2., 4.])
    return vertices*scale, np.asarray(faces)


def test_all_public_primitive_parameters_are_named_dictionaries():
    fit = PrimitiveFitting(np.eye(3), [[0, 1, 2]])
    methods = dict(Plane='fit_planar', Cylinder='fit_cylinder', Sphere='fit_sphere',
                   Cone='fit_cone', Torus='fit_torus', ExtrusionDirection='fit_extrusion_direction')
    for kind, method in methods.items():
        rate, parameters = getattr(fit, method)([0])
        assert isinstance(parameters, dict)
        assert parameters['type'] == kind
        assert all(name in parameters for name, _ in FIELDS[kind])
        assert isinstance(parameters['valid'], bool)
        assert isinstance(json.loads(json.dumps(parameters.as_dict())), dict)
    plane = fit.fit_planar([0])[1]
    np.testing.assert_allclose(fit.v @ plane['normal']+plane['offset'], 0., atol=1e-14)


@pytest.mark.parametrize('closed,scale,rotated', [(True, 1e-3, True), (False, 1., False)])
def test_complete_spline_fit_retains_profile_topology_and_geometry(closed, scale, rotated):
    v, f = freeform_side(closed, scale, rotated)
    fitting = PrimitiveFitting(v, f)
    rate, params = fitting.fit_extrusion(np.arange(len(f)))
    assert rate > .9 and isinstance(params, dict) and params['valid']
    assert params['type'] == 'SplineExtrusion'
    assert params['spline_periodic'] is closed
    assert params['spline_degree'] == 3
    assert params['surface_control_net'].shape[1:] == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(params['axis']), 1., atol=1e-12)
    distances, normals, curvature = surface_residuals(params, v, with_curvature=True)
    assert max(distances) < .01*np.linalg.norm(np.ptp(v, axis=0))
    assert np.all(np.isfinite(curvature))
    np.testing.assert_allclose(normals @ params['axis'], 0., atol=1e-12)
    encoded = json.loads(json.dumps(params.as_dict()))
    assert 'spline_control_points' in encoded and 'surface_control_net' in encoded
    restored = named_parameters('SplineExtrusion', encoded)
    np.testing.assert_allclose(surface_residuals(restored, v)[0], distances, atol=scale*1e-12)


def test_seg_classifier_merge_and_boundary_energy_keep_complete_spline_parameters():
    v, f = freeform_side()
    split = len(f)//2
    pm = PatchMesh(v, f, {0: list(range(split)), 1: list(range(split, len(f)))})
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type(allow_spline=True); bt.get_all_borders()
    assert all(node['type'] == 'SplineExtrusion' for _, node in pm.graph.nodes(data=True))
    bt.combine_patches_by_fitting(allow_spline=True)
    assert len(pm.graph) == 1
    node = next(iter(pm.graph.nodes(data=True)))[1]
    assert isinstance(node['params'], FittingParameters)
    assert 'spline_control_points' in node['params']
    assert SurfaceFitter(v, f).score('SplineExtrusion', node['params'], np.arange(len(f))) > .9
    energy = _data(pm, node, np.arange(len(f)), .1)
    assert np.isfinite(energy).all()


def test_direction_only_and_disconnected_profiles_are_not_complete_surface_fits():
    v, f = freeform_side()
    duplicated = PrimitiveFitting(np.vstack([v, v+[4., 0., 0.]]), np.vstack([f, f+len(v)]))
    assert duplicated.fit_extrusion_direction(np.arange(2*len(f)))[0] > .9
    rate, params = duplicated.fit_extrusion(np.arange(2*len(f)))
    assert rate == 0. and not params['valid']
    fit = PrimitiveFitting(v, f)
    rate, params = fit.fit_extrusion(np.arange(len(v)), is_v_id=True)
    assert rate == 0. and not params['valid']


def test_spline_cache_reuses_exact_points_and_invalidates_changed_parameters(monkeypatch):
    from primitive_fitting import spline_extrusion as spline

    x = np.linspace(-1., 1., 16)
    profile = np.c_[x, .2*np.sin(3*x)]
    params = spline.extrusion_parameters(
        spline.fit_open_bspline(profile), np.zeros(3), np.array([0., 0., 1.]),
        np.eye(3)[:, :2], np.array([0., 2.]),
    )
    points = np.array([[-.8, .1, 0.], [-.8, .1, 2.], [.6, -.1, 0.], [.6, -.1, 2.]])
    spline._cached_spline_projection.cache_clear()
    calls = []
    minimize = spline.scipy.optimize.minimize_scalar
    def count(*args, **kwargs):
        calls.append(1)
        return minimize(*args, **kwargs)
    monkeypatch.setattr(spline.scipy.optimize, 'minimize_scalar', count)
    first = spline.surface_residuals(params, points)
    assert len(calls) == 2
    repeat = spline.surface_residuals(params, points, with_curvature=True)
    clone = named_parameters('SplineExtrusion', params.as_dict())
    restored = spline.surface_residuals(clone, points)
    assert len(calls) == 2
    for old, new, copied in zip(first, repeat[:2], restored):
        np.testing.assert_array_equal(old, new)
        np.testing.assert_array_equal(old, copied)
    assert np.isfinite(repeat[2]).all()
    params['spline_control_points'][:, 1] += .1
    changed = spline.surface_residuals(params, points)
    assert len(calls) == 4
    assert np.any(changed[0] != first[0])
    # A plain explicit profile bypasses the memo table and checks stale values.
    expected = spline.surface_residuals(params, points, _profile=tuple(spline.prepare_spline_profile(params)))
    for actual, value in zip(changed, expected):
        np.testing.assert_array_equal(actual, value)
    params['basis'] = params['basis'] @ np.array([[0., -1.], [1., 0.]])
    moved = spline.surface_residuals(params, points, signed=True, with_curvature=True)
    direct = spline.surface_residuals(params, points, signed=True, with_curvature=True,
                                      _profile=tuple(spline.prepare_spline_profile(params)))
    for actual, value in zip(moved, direct):
        np.testing.assert_array_equal(actual, value)


def test_vectorized_spline_projection_matches_scalar_solver():
    from primitive_fitting import spline_extrusion as spline

    angle = np.linspace(0., 2*np.pi, 180, endpoint=False)
    profile = np.c_[np.cos(angle)*(1+.15*np.cos(3*angle)), .7*np.sin(angle)]
    params = spline.extrusion_parameters(
        spline._fit_periodic_bspline(profile), np.zeros(3), np.array([0., 0., 1.]),
        np.eye(3)[:, :2], np.array([0., 2.]),
    )
    prepared = spline.prepare_spline_profile(params)
    points = profile + np.c_[.015*np.sin(7*angle), .01*np.cos(5*angle)]
    nearest = prepared[5].query(points)[1]
    _, batch_positions, batch_distances, batch_tangents = spline._project_spline_points(
        prepared, points, nearest
    )
    scalar = [spline._project_spline_point(prepared, point, index)
              for point, index in zip(points, nearest)]
    np.testing.assert_allclose(batch_positions, [item[1] for item in scalar], atol=2e-7)
    np.testing.assert_allclose(batch_distances, [item[2] for item in scalar], atol=2e-7)
    scalar_tangents = np.asarray([item[3] for item in scalar])
    alignment = abs(np.einsum('ij,ij->i', batch_tangents, scalar_tangents))
    alignment /= np.linalg.norm(batch_tangents, axis=1)*np.linalg.norm(scalar_tangents, axis=1)
    assert np.min(alignment) > 1-1e-10
