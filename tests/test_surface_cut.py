"""Real geometry checks for uniform surface tracing and circle selection."""

import numpy as np
import pytest

pytest.importorskip('openmesh')
pytest.importorskip('triangle')
import trimesh
import scipy.interpolate

from patch_graph.patch_mesh import PatchMesh
from cutting.surface import SurfaceTracingCut, SurfaceCutError
from primitive_fitting.spline_extrusion import _fit_periodic_bspline, extrusion_parameters


def disk(profile):
    n = len(profile)
    v = np.vstack([[[0., 0., 0.]], np.c_[profile, np.zeros(n)], np.c_[2*profile, np.zeros(n)]])
    faces = []
    for i in range(n):
        j = (i+1) % n
        faces.extend([[0, 1+i, 1+j], [1+i, 1+n+i, 1+n+j], [1+i, 1+n+j, 1+j]])
    return v, np.asarray(faces), list(range(1, n//2+2))


def reference_case(kind, scale=1.):
    angles = np.arange(16)*2*np.pi/16
    profile = np.c_[np.cos(angles), np.sin(angles)]*scale
    params = {
        'Plane': np.array([0., 1., 0., 0.]),
        'Cylinder': np.array([0., 0., 0., 0., 0., 1., scale]),
        'Sphere': np.array([0., 0., 0., scale]),
        'Cone': np.array([0., 0., -scale, 0., 0., 1., np.pi/4]),
        'Torus': np.array([0., 0., 0., 0., 0., 1., 1.3*scale, .3*scale]),
    }.get(kind)
    if kind == 'SplineExtrusion':
        dense_angles = np.arange(48)*2*np.pi/48
        spline = _fit_periodic_bspline(np.c_[np.cos(dense_angles), np.sin(dense_angles)]*scale)
        params = extrusion_parameters(spline, np.zeros(3), np.array([0., 0., 1.]),
                                      np.eye(3)[:, :2], np.array([-scale, scale]))
        profile = np.asarray(scipy.interpolate.splev(np.arange(16)/16,
                   (spline['spline_knots'], spline['spline_control_points'].T, 3))).T
    return (*disk(profile), params)


def test_rejects_duplicate_projected_constraint_vertices(monkeypatch):
    import triangle

    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                         [.25, .25, 0.], [.25, .25, 0.]])
    pm = PatchMesh(vertices[:3], np.array([[0, 1, 2]]), {0: [0]})
    cutter = SurfaceTracingCut(pm, verbose=False)
    monkeypatch.setattr(triangle, 'triangulate', lambda *_: pytest.fail('Invalid native input'))
    from collections import defaultdict

    with pytest.raises(SurfaceCutError, match='Invalid projected constraint vertices'):
        cutter._triangulate(list(vertices), {0: {(0, 3), (1, 4)}}, defaultdict(set))


def test_triangulates_split_edge_without_overlapping_boundary_constraints(monkeypatch):
    from collections import defaultdict

    import triangle

    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                         [.25, 0., 0.], [.5, 0., 0.], [.75, 0., 0.]])
    pm = PatchMesh(vertices[:3], np.array([[0, 1, 2]]), {0: [0]})
    cutter = SurfaceTracingCut(pm, verbose=False)
    triangulate = triangle.triangulate

    def verify(data, options):
        assert set(map(tuple, data['segments'])) == {
            (0, 2), (1, 2), (0, 3), (3, 4), (4, 5), (1, 5),
        }
        return triangulate(data, options)

    monkeypatch.setattr(triangle, 'triangulate', verify)
    faces, sources = cutter._triangulate(
        list(vertices), {0: {(0, 1), (0, 4), (1, 4)}}, defaultdict(set, {(0, 1): {3, 4, 5}}),
    )
    assert len(faces) == 4 and np.all(sources == 0)


@pytest.mark.parametrize('kind', ['Plane', 'Cylinder', 'Sphere', 'Cone', 'Torus', 'SplineExtrusion'])
def test_every_surface_type_closes_and_separates_without_changing_source_geometry(kind):
    v, f, guide, params = reference_case(kind)
    original_v, original_f = v.copy(), f.copy()
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    cutter = SurfaceTracingCut(pm, verbose=False, curve_tolerance=.01, max_depth=5)
    parts = cutter.cut_from_to([(guide[0], guide[-1], guide)], kind, params)
    assert len(parts) == 2 and cutter.stats['closed'] and cutter.stats['separating']
    meshes = [trimesh.Trimesh(p['v'], p['f'], process=False) for p in parts]
    assert sum(m.area for m in meshes) == pytest.approx(trimesh.Trimesh(v, f, process=False).area, rel=1e-10)
    for part, mesh in zip(parts, meshes):
        assert mesh.is_winding_consistent and np.all(mesh.area_faces > 0)
        np.testing.assert_array_equal(np.sort(np.concatenate(part['patch'])), np.arange(len(part['f'])))
        assert np.all(abs(part['v'][:, 2]) < 1e-12)
    np.testing.assert_array_equal(v, original_v)
    np.testing.assert_array_equal(f, original_f)


def test_shortest_circle_is_selected_among_multiple_real_return_paths():
    # Four-triangle hills share a zero-height valley grid. A valley edge has
    # several surface return paths; the shortest goes around one adjacent cell.
    v = [[float(x), float(y), 0.] for y in range(4) for x in range(4)]
    f = []
    for y in range(3):
        for x in range(3):
            center = len(v); v.append([x+.5, y+.5, 1.])
            corners = [4*y+x, 4*y+x+1, 4*(y+1)+x+1, 4*(y+1)+x]
            f.extend([[a, b, center] for a, b in zip(corners, corners[1:]+corners[:1])])
    v, f = np.asarray(v), np.asarray(f)
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    cutter = SurfaceTracingCut(pm, verbose=False)
    parts = cutter.cut_from_to([(5, 6, [5, 6])], 'Plane', [0., 0., 1., 0.])
    assert len(parts) == 2
    assert cutter.stats['return_length'] == pytest.approx(3.)
    assert cutter.stats['paths_tested'] == 1


def test_return_path_does_not_only_cut_out_the_reference_patch():
    v = [[float(x), float(y), 0.] for y in range(4) for x in range(4)]
    f = []
    for y in range(3):
        for x in range(3):
            center = len(v)
            v.append([x+.5, y+.5, 1.])
            corners = [4*y+x, 4*y+x+1, 4*(y+1)+x+1, 4*(y+1)+x]
            f.extend([[a, b, center] for a, b in zip(corners, corners[1:]+corners[:1])])
    v, f = np.asarray(v), np.asarray(f)
    reference = list(range(4, 8))
    remainder = [fid for fid in range(len(f)) if fid not in reference]
    pm = PatchMesh(v, f, {0: reference, 1: remainder})
    cutter = SurfaceTracingCut(pm, verbose=False)
    parts = cutter.cut_from_to(
        [(5, 6, [5, 6])], 'Plane', [0., 0., 1., 0.], reference_p_id=0
    )
    assert len(parts) == 2
    assert cutter.stats['reference_only_paths'] == 1
    assert cutter.stats['paths_tested'] == 2
    assert all(not set(part['source_faces']) <= set(reference) for part in parts)


def test_surface_cut_is_stable_under_small_scale_rotation_and_translation():
    from scipy.spatial.transform import Rotation
    v, f, guide, params = reference_case('Sphere', scale=1e-3)
    rotation = Rotation.from_euler('xyz', [19., 27., 41.], degrees=True).as_matrix()
    offset = np.array([2., -3., 4.])
    v = v @ rotation.T+offset
    params[:3] = offset
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    result = SurfaceTracingCut(pm, verbose=False, curve_tolerance=1e-5, max_depth=5).cut_from_to(
        [(guide[0], guide[-1], guide)], 'Sphere', params)
    assert len(result) == 2
    expected = trimesh.Trimesh(v, f, process=False).area
    actual = sum(trimesh.Trimesh(p['v'], p['f'], process=False).area for p in result)
    assert actual == pytest.approx(expected, rel=1e-8)


def test_closed_circle_on_torus_need_not_separate_the_mesh():
    nu, nv = 16, 8
    u, w = np.meshgrid(np.arange(nu)*2*np.pi/nu, np.arange(nv)*2*np.pi/nv, indexing='ij')
    v = np.c_[((2+.5*np.cos(w))*np.cos(u)).ravel(),
              ((2+.5*np.cos(w))*np.sin(u)).ravel(), (.5*np.sin(w)).ravel()]
    f = []
    for i in range(nu):
        for j in range(nv):
            a, b = i*nv+j, ((i+1)%nu)*nv+j
            c, d = i*nv+(j+1)%nv, ((i+1)%nu)*nv+(j+1)%nv
            f.extend([[a, b, c], [b, d, c]])
    f = np.asarray(f)
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    guide = [i*nv for i in range(nu//2+1)]
    with pytest.raises(SurfaceCutError) as failure:
        SurfaceTracingCut(pm, verbose=False).cut_from_to([(guide[0], guide[-1], guide)], 'Plane', [0., 0., 1., 0.])
    assert failure.value.reason == 'nonseparating_circle'


def test_missing_closure_and_invalid_reference_fail_without_modifying_input():
    v, f, guide, _ = reference_case('Plane')
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    with pytest.raises(SurfaceCutError) as failure:
        SurfaceTracingCut(pm, verbose=False).cut_from_to([(guide[0], guide[-1], guide)], 'Plane', [0., 1., 0., .1])
    assert failure.value.reason == 'endpoints_off_surface'
    with pytest.raises(SurfaceCutError) as failure:
        SurfaceTracingCut(pm, verbose=False).cut_from_to([(guide[0], guide[-1], guide)], 'Plane', [0., 0., 0., 0.])
    assert failure.value.reason == 'invalid_surface'
    original_v, original_f = v.copy(), f.copy()
    with pytest.raises(SurfaceCutError) as failure:
        SurfaceTracingCut(pm, verbose=False).cut_from_to([(guide[0], guide[-1], guide)], 'Plane', [0., 0., 1., 0.])
    assert failure.value.reason == 'no_return_path'
    np.testing.assert_array_equal(v, original_v)
    np.testing.assert_array_equal(f, original_f)


def test_reference_constant_cache_tracks_mutated_plane_cylinder_and_cone_parameters():
    from cutting.surface import ReferenceSurface

    points = np.array([[1., 0., 0.], [0., 0., 1.]])
    plane = ReferenceSurface('Plane', [0., 0., 2., -2.])
    np.testing.assert_array_equal(plane.values(points), [-1., 0.])
    plane.params['normal'][:] = [2., 0., 0.]
    np.testing.assert_array_equal(plane.values(points), [0., -1.])
    cylinder = ReferenceSurface('Cylinder', [0., 0., 0., 0., 0., 1., 1.])
    np.testing.assert_array_equal(cylinder.values(points), [0., -1.])
    cylinder.params['axis'][:] = [1., 0., 0.]
    np.testing.assert_array_equal(cylinder.values(points), [-1., 0.])
    cylinder.params['axis_point'][:] = [0., 1., 0.]
    np.testing.assert_array_equal(cylinder.values(points), [0., np.sqrt(2.)-1.])
    cone = ReferenceSurface('Cone', [0., 0., 0., 0., 0., 1., np.pi/4])
    np.testing.assert_allclose(cone.values([[1., 0., 1.]]), [0.], atol=1e-15)
    cone.params['half_angle'] = np.pi/6
    np.testing.assert_array_equal(cone.values([[1., 0., 1.]]), [np.cos(np.pi/6)-np.sin(np.pi/6)])


def test_cylinder_pruning_keeps_intersection_hidden_from_vertex_signs():
    from cutting.surface import ReferenceSurface

    cylinder = ReferenceSurface('Cylinder', [0., 0., 0., 0., 0., 1., 1.])
    exterior = [[1.01, -0.4, 0.], [1.01, 0.4, 0.], [1.03, 0., 0.5]]
    crossing = [[-1.1, 0., 0.], [1.1, 0., 0.], [0., 1.1, 0.5]]
    triangles = np.array([exterior, crossing])
    assert np.all(cylinder.values(triangles) > 0)
    np.testing.assert_array_equal(cylinder.excludes_zero(triangles, 1e-8), [True, False])


def test_torus_pruning_distinguishes_tube_interior_from_crossing_the_hole():
    from cutting.surface import ReferenceSurface

    torus = ReferenceSurface('Torus', [0., 0., 0., 0., 0., 1., 2., .5])
    interior = [[2., 0., 0.], [2.05, .02, .05], [1.95, -.01, -.05]]
    crossing = [[1.8, .1, 0.], [-1.8, .1, 0.], [0., 1.8, 0.]]
    triangles = np.array([interior, crossing])
    assert np.all(torus.values(triangles) < 0)
    np.testing.assert_array_equal(torus.excludes_zero(triangles, 1e-8), [True, False])


def test_triangle_backend_rejection_is_a_rejected_cut(monkeypatch):
    from collections import defaultdict

    import triangle

    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    pm = PatchMesh(vertices, np.array([[0, 1, 2]]), {0: [0]})

    def reject(*args):
        raise RuntimeError('Triangulation failed')

    monkeypatch.setattr(triangle, 'triangulate', reject)
    cutter = SurfaceTracingCut(pm, verbose=False)
    points = [*vertices, np.array([0.5, 0., 0.])]
    with pytest.raises(SurfaceCutError) as failure:
        cutter._triangulate(points, {0: {(2, 3)}}, defaultdict(set, {(0, 1): {3}}))
    assert failure.value.reason == 'triangulation_failed'
    np.testing.assert_array_equal(pm.f, [[0, 1, 2]])


def test_shared_reference_reuses_geometry_without_reusing_guide():
    vertices, faces, first, params = reference_case('Cylinder')
    pm = PatchMesh(vertices, faces, {0: list(range(len(faces)))})
    cutter = SurfaceTracingCut(pm, verbose=False, curve_tolerance=.01, max_depth=5)
    cache = {}
    cutter.cut_from_to([(first[0], first[-1], first)], 'Cylinder', params, intersection_cache=cache)
    second = [*range(first[-1], 17), first[0]]
    operation = [(second[0], second[-1], second)]
    shared = cutter.cut_from_to(operation, 'Cylinder', params, intersection_cache=cache)
    assert cutter.stats['intersection_reused'] and len(cache) == 1
    fresh = cutter.cut_from_to(operation, 'Cylinder', params)
    for cached_part, fresh_part in zip(shared, fresh):
        for key in ('v', 'f', 'source_faces'):
            np.testing.assert_array_equal(cached_part[key], fresh_part[key])
