"""Analytic decomposition precedes flexible spline-extrusion acceptance."""

import numpy as np
import pytest

pytest.importorskip('openmesh')

from primitive_fitting.fitting import PrimitiveFitting
from patch_segment.surface_fitting import SurfaceFitter
from patch_graph.patch_mesh import PatchMesh, BorderType
from cutting import hierarchical


def extrude(profile, closed=False):
    n = len(profile)
    v = np.vstack([np.c_[profile, np.full(n, z)] for z in (0., 1., 2.)])
    f = []
    for k in range(2):
        for i in range(n if closed else n-1):
            j = (i+1) % n
            a, b = k*n+i, k*n+j
            f.extend([[a, b, b+n], [a, b+n, a+n]])
    return v, np.asarray(f)


def compound_profile():
    phi = np.linspace(-np.pi/2, 0., 33)
    return np.vstack([np.c_[np.linspace(-2., 0., 17, endpoint=False), np.zeros(17)],
                      np.c_[np.cos(phi), 1+np.sin(phi)],
                      np.c_[np.ones(16), np.linspace(1., 3., 17)[1:]]])


def test_preferred_spline_cannot_precede_an_acceptable_analytic_primitive():
    calls = []
    class Fitter:
        def fit_planar(self, ids):
            calls.append('Plane'); return 0., np.full(4, np.nan)
        def fit_cylinder(self, ids):
            calls.append('Cylinder'); return 1., np.array([0., 0., 0., 0., 0., 1., 1.])
        def fit_spline_extrusion(self, ids):
            pytest.fail('Spline must not bypass an acceptable cylinder')
    result = SurfaceFitter([], [], fitter=Fitter()).fit([0], preferred=('SplineExtrusion',))
    assert result['type'] == 'Cylinder' and calls == ['Plane', 'Cylinder']


def test_no_concavity_weak_coarse_fit_still_enters_terminal_vsa():
    # The smooth plane/cylinder compound passes coarse 90% acceptance as a
    # single approximate analytic support, despite the arc's substantial area.
    phi = np.linspace(-np.pi/2, 0., 17)
    profile = np.vstack([np.c_[np.linspace(-2., 0., 241, endpoint=False), np.zeros(241)],
                         np.c_[np.cos(phi), 1+np.sin(phi)]])
    v, f = extrude(profile)
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type(); bt.get_all_borders()
    assert pm.graph.nodes[0]['type'] in {'Plane', 'Cylinder', 'Sphere', 'Cone', 'Torus'}
    assert .9 < pm.graph.nodes[0]['fit_rate'] < .99
    def forbidden(prompt):
        pytest.fail('A smooth terminal patch must not ask to cut')
    np.random.seed(13)
    stats = {}
    parts = hierarchical.mesh_segment(v, f, patch2f=pm.patch2f, visualize=False, verbose=False,
                                     input_fn=forbidden, vsa_max_proxies=8, vsa_max_iters=20,
                                     timing_stats=stats)
    assert len(parts) == 1 and len(parts[0]['patch']) == 2
    assert stats['stages']['vsa']['calls'] == 1
    result = PatchMesh(parts[0]['v'], parts[0]['f'], parts[0]['patch'])
    classified = BorderType(result, visualize=False, verbose=False)
    classified.get_patch_type()
    assert sorted(n['type'] for _, n in result.graph.nodes(data=True)) == ['Cylinder', 'Plane']
    assert all(n['fit_rate'] > .99 for _, n in result.graph.nodes(data=True))
    np.testing.assert_array_equal(parts[0]['v'], v)
    np.testing.assert_array_equal(parts[0]['f'], f)


def test_high_confidence_sphere_does_not_run_vsa(monkeypatch):
    import trimesh
    from patch_segment import core
    mesh = trimesh.creation.icosphere(subdivisions=2)
    v, f = np.array(mesh.vertices), np.array(mesh.faces)
    def forbidden(*args, **kwargs):
        pytest.fail('A complete single primitive must remain intact')
    monkeypatch.setattr(core, 'VSA', forbidden)
    parts = hierarchical.mesh_segment(v, f, patch2f={0: list(range(len(f)))},
                                     visualize=False, verbose=False, input_fn=forbidden)
    assert len(parts) == 1 and len(parts[0]['patch']) == 1


def test_c1_plane_cylinder_plane_is_decomposed_before_extrusion_fallback():
    v, f = extrude(compound_profile())
    saved_v, saved_f = v.copy(), f.copy()
    # This whole patch really CAN be represented by the flexible spline.
    rate, old_spline = PrimitiveFitting(v, f).fit_extrusion(np.arange(len(f)))
    assert rate > .9
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    # An old cached spline label must not skip the new staged recognition.
    pm.graph.nodes[0].update(type='SplineExtrusion', params=old_spline,
                            fit_rate=rate, fitted_version=0)
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type(); bt.get_all_borders()
    assert pm.graph.nodes[0]['type'] == 'Others'
    np.random.seed(13)
    bt.refine_unfitted_patches(max_proxies=8, max_iters=20)
    assert sorted(node['type'] for _, node in pm.graph.nodes(data=True)) == ['Cylinder', 'Plane', 'Plane']
    assert bt.refinement_stats['analytic_decompositions'] == 1
    assert bt.refinement_stats['spline_fallbacks'] == 0
    np.testing.assert_array_equal(np.sort(np.concatenate(list(pm.patch2f.values()))), np.arange(len(f)))
    np.testing.assert_array_equal(v, saved_v); np.testing.assert_array_equal(f, saved_f)


def test_free_curve_uses_spline_when_vsa_analytic_description_is_more_complex():
    angle = np.arange(48)*2*np.pi/48
    radius = 1+.22*np.cos(3*angle)
    v, f = extrude(np.c_[radius*np.cos(angle), .75*radius*np.sin(angle)], closed=True)
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type(); bt.get_all_borders()
    np.random.seed(13)
    bt.refine_unfitted_patches(max_proxies=12, max_iters=20)
    assert len(pm.graph) == 1 and pm.graph.nodes[0]['type'] == 'SplineExtrusion'
    record = bt.refinement_stats['regions'][0]
    assert record['decision'] == 'spline_fallback'
    assert record['analytic_complexity'] > record['spline_complexity']
    bt.get_patch_type()
    assert pm.graph.nodes[0]['type'] == 'SplineExtrusion'
    assert bt.refine_unfitted_patches(max_proxies=12, max_iters=20) == 0


def test_spline_reuse_cannot_absorb_an_existing_analytic_neighbor():
    profile = compound_profile()
    v, f = extrude(profile)
    segment = (np.arange(len(f))//2) % (len(profile)-1)
    planar = np.flatnonzero(segment < 17)
    other = np.flatnonzero(segment >= 17)
    pm = PatchMesh(v, f, {0: planar, 1: other})
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type(allow_spline=True); bt.get_all_borders()
    rate, whole = PrimitiveFitting(v, f).fit_extrusion(np.arange(len(f)))
    assert rate > .9 and pm.graph.nodes[0]['type'] == 'Plane'
    pm.graph.nodes[1].update(type='SplineExtrusion', params=whole, fit_rate=rate, fitted_version=0)
    assert bt._get_surface_fitter().score('SplineExtrusion', whole, np.arange(len(f))) > .9
    bt.combine_patches_by_fitting(allow_spline=True)
    assert len(pm.graph) == 2
    assert pm.graph.nodes[0]['type'] == 'Plane'
    assert pm.graph.nodes[1]['type'] == 'SplineExtrusion'


@pytest.mark.parametrize('failure_reason', [None, 'no_return_path', 'invalid_surface'])
def test_unknown_is_refined_only_after_both_cut_methods_fail(monkeypatch, failure_reason):
    from cutting.surface import SurfaceCutError
    events = []
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    f = np.array([[0, 1, 2]])
    class Borders:
        def __init__(self, pm, **kwargs): self.patch_mesh = pm
        def get_patch_type(self):
            self.patch_mesh.graph.nodes[0]['type'] = 'Others'
        def combine_patches_by_fitting(self, visualize): pass
        def get_all_borders(self): self.patch_mesh.graph.add_edge(0, 1, border_type=1)
        def refine_unfitted_patches(self, **kwargs):
            events.append('terminal-refine'); return 0
        def cut_by_concave_border(self): events.append('circle-cut'); return False, []
        def cut_by_concave_curve(self):
            events.append('curve-cut')
            if failure_reason:
                raise SurfaceCutError(failure_reason, 'test failure')
            return False, []
    monkeypatch.setattr(hierarchical, 'BorderType', Borders)
    def answer(prompt): events.append('consent'); return 'y'
    if failure_reason == 'invalid_surface':
        with pytest.raises(SurfaceCutError, match='test failure'):
            hierarchical.mesh_segment(v, f, patch2f={0: [0]}, visualize=False,
                                      verbose=False, input_fn=answer)
        assert events == ['consent', 'circle-cut', 'curve-cut']
    else:
        hierarchical.mesh_segment(v, f, patch2f={0: [0]}, visualize=False,
                                  verbose=False, input_fn=answer)
        assert events == ['consent', 'circle-cut', 'curve-cut', 'terminal-refine']


def test_successful_cuts_refit_children_before_terminal_refinement(monkeypatch):
    from patch_segment import core

    events, instances = [], []
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    f = np.array([[0, 1, 2]])

    class Borders:
        def __init__(self, pm, **kwargs):
            self.patch_mesh, self.level = pm, len(instances)
            self.refined = False
            instances.append(self)

        def get_patch_type(self):
            events.append(('fit', self.level))
            self.patch_mesh.graph.nodes[0]['type'] = 'Others'

        def combine_patches_by_fitting(self, visualize):
            events.append(('merge', self.level))

        def get_all_borders(self):
            if self.level < 2 or self.refined:
                self.patch_mesh.graph.add_edge(0, 1, border_type=1)

        def cut_by_concave_border(self):
            events.append(('cut', self.level))
            return True, [dict(v=self.patch_mesh.v + 1, f=f)]

        def refine_unfitted_patches(self, **kwargs):
            events.append(('terminal-refine', self.level))
            self.refined = True
            self.patch_mesh.patch2f = {0: [0]}
            return 1

    monkeypatch.setattr(hierarchical, 'BorderType', Borders)
    monkeypatch.setattr(core, 'pre_split', lambda *args, **kwargs: ({0: [0]}, None, None))
    parts = hierarchical.mesh_segment(v, f, patch2f={0: [0]}, visualize=False,
                                     verbose=False, input_fn=lambda _: 'y')
    assert events == [('fit', 0), ('merge', 0), ('cut', 0),
                      ('fit', 1), ('merge', 1), ('cut', 1),
                      ('fit', 2), ('merge', 2), ('terminal-refine', 2)]
    assert len(parts) == 1 and parts[0]['patch'] is instances[2].patch_mesh.patch2f
    np.testing.assert_array_equal(parts[0]['v'], v + 2)
    np.testing.assert_array_equal(parts[0]['f'], f)
