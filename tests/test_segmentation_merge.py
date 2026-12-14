"""Graph consistency, analytic merging and coarse/VSA phase regressions."""

import numpy as np
import pytest

pytest.importorskip('openmesh')
import networkx as nx
import trimesh

from cutting import hierarchical
from patch_graph.patch_mesh import BorderType, PatchMesh
from patch_segment import core
from patch_segment.surface_fitting import SurfaceFitter


def strips(count=4):
    v = np.array([[i, j, 0.] for i in range(count+1) for j in range(2)])
    f = np.array([[2*i, 2*i+2, 2*i+1] for i in range(count)] +
                 [[2*i+1, 2*i+2, 2*i+3] for i in range(count)])
    return v, f, {10*i: [i, i+count] for i in range(count)}


def consistent(pm):
    graph = pm.graph
    assert set(graph) == set(pm.patch2f) == set(pm.patch2v) == set(pm._vertex_sets)
    assert pm.patch_num == len(graph)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(pm.patch2f.values()))), np.arange(len(pm.f)))
    for p, node in graph.nodes(data=True):
        assert node['f'] == pm.patch2f[p]
        assert node['v'] == pm.patch2v[p]
        np.testing.assert_array_equal(pm.f2patch[node['f']], p)
        assert set(node['v']) == set(np.unique(pm.f[node['f']]))
    for vertex, owners in pm.v2patch.items():
        assert set(owners) == {p for p, ids in pm.patch2v.items() if vertex in ids}
    assert set(pm.p_p_adj) == set(graph.edges)
    for _, _, edge in graph.edges(data=True):
        assert isinstance(edge['border_type'], int)
        assert np.isfinite(edge['convexity'])
        assert edge['border_v'] and not edge['dirty']


def test_pre_split_preserves_faces_at_a_welded_disconnected_vertex_fan():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                         [-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    first = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    second = np.array([0, 4, 5, 6])[first[:, ::-1]]
    faces = np.concatenate((first, second))
    patches, _, _ = core.pre_split(vertices, faces, verbose=False)
    pm = PatchMesh(vertices, faces, patches)
    np.testing.assert_array_equal(np.sort(np.concatenate(patches)), np.arange(len(faces)))
    assert all(np.all(ids < 4) or np.all(ids >= 4) for ids in patches)
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_all_borders()
    consistent(pm)


def test_border_type_uses_local_dihedral_sign_when_patch_average_disagrees(monkeypatch):
    mesh = trimesh.creation.box()
    _, labels = np.unique(np.round(mesh.face_normals), axis=0, return_inverse=True)
    patches = {patch_id: np.flatnonzero(labels == patch_id)
               for patch_id in np.unique(labels)}
    pm = PatchMesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), patches)
    bt = BorderType(pm, visualize=False, verbose=False)
    first, second = next(iter(pm.graph.edges))

    projected_vec = bt.projected_vec
    monkeypatch.setattr(
        bt, 'projected_vec',
        lambda normal, vectors: -projected_vec(normal, vectors)
    )

    kind, strength = bt.get_border_type(first, second)
    assert kind == 2
    assert strength > 0


def test_coplanar_chain_merges_completely_without_replacing_graph():
    v, f, patches = strips()
    original = f.copy()
    pm = PatchMesh(v, f, patches)
    graph = pm.graph
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type();bt.get_all_borders()
    # Old code unnecessarily required flat boundaries; a fitted support wins.
    nx.set_edge_attributes(graph, 2, 'border_type')
    stats = bt.combine_patches_by_fitting()
    assert pm.graph is graph and len(graph) == 1
    assert stats['merges'] == 3 and stats['reused_fits'] == 3
    assert next(iter(graph.nodes(data=True)))[1]['type'] == 'Plane'
    consistent(pm)
    assert bt.combine_patches_by_fitting()['attempts'] == 0
    np.testing.assert_array_equal(f, original)


@pytest.mark.parametrize('kind', ['Sphere', 'Cone', 'Cylinder', 'Torus'])
def test_all_curved_surface_families_can_merge(kind):
    if kind == 'Sphere':
        mesh = trimesh.creation.icosphere(subdivisions=1)
        sides = np.flatnonzero(mesh.triangles_center[:, 2] >= 0)
        patches = {0: sides, 1: np.setdiff1d(np.arange(len(mesh.faces)), sides)}
        expected = 1
    elif kind in ('Cone', 'Cylinder'):
        mesh = (trimesh.creation.cone(radius=2, height=4, sections=32) if kind == 'Cone'
                else trimesh.creation.cylinder(radius=2, height=4, sections=16))
        sides = np.flatnonzero(np.abs(mesh.face_normals[:, 2]) < .9)
        groups = np.array_split(sides, 4 if kind == 'Cone' else 16)
        caps = np.flatnonzero(np.abs(mesh.face_normals[:, 2]) >= .9)
        groups.extend([caps] if kind == 'Cone' else [caps[mesh.face_normals[caps, 2] > 0],
                                                    caps[mesh.face_normals[caps, 2] < 0]])
        patches, expected = dict(enumerate(groups)), 2 if kind == 'Cone' else 3
    else:
        nu, nv = 24, 16
        u, w = np.meshgrid(np.arange(nu)*2*np.pi/nu, np.arange(nv)*2*np.pi/nv, indexing='ij')
        v = np.c_[((3+.7*np.cos(w))*np.cos(u)).ravel(),
                  ((3+.7*np.cos(w))*np.sin(u)).ravel(), (.7*np.sin(w)).ravel()]
        faces = []
        for i in range(nu):
            for j in range(nv):
                a, b, c, d = i*nv+j, ((i+1)%nu)*nv+j, i*nv+(j+1)%nv, ((i+1)%nu)*nv+(j+1)%nv
                faces.extend([[a, b, c], [b, d, c]])
        mesh = trimesh.Trimesh(v, np.asarray(faces), process=False)
        patches = {0: np.arange(nu*nv), 1: np.arange(nu*nv, 2*nu*nv)}
        expected = 1
    pm = PatchMesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), patches)
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type();bt.get_all_borders();bt.combine_patches_by_fitting()
    assert len(pm.graph) == expected
    assert kind in {node['type'] for _, node in pm.graph.nodes(data=True)}
    consistent(pm)


def test_others_can_merge_if_union_fits_and_extrusion_is_not_used():
    mesh = trimesh.creation.icosphere(subdivisions=1)
    pm = PatchMesh(np.asarray(mesh.vertices), np.asarray(mesh.faces),
                   np.array_split(np.arange(len(mesh.faces)), 2))
    bt = BorderType(pm, visualize=False, verbose=False)
    for _, node in pm.graph.nodes(data=True):
        node.update(type='Others', params=[], fit_rate=0., fitted_version=0)
    bt.combine_patches_by_fitting()
    assert len(pm.graph) == 1 and pm.graph.nodes[0]['type'] == 'Sphere'
    assert 'Extrusion' not in bt._get_surface_fitter().calls
    consistent(pm)


def test_partition_rejection_is_atomic_and_graph_rebuild_preserves_reference():
    v, f, patches = strips(3)
    pm = PatchMesh(v, f, patches)
    graph, old_faces = pm.graph, pm.patch2f.copy()
    for invalid in ({0: [0]}, {0: list(range(len(f))), 1: [0]}, {0: [-1]}):
        with pytest.raises(ValueError):
            pm.set_partition(invalid)
        assert pm.patch2f == old_faces and pm.graph is graph
    pm.set_partition({7: list(range(len(f)))})
    pm.construct_graph()
    assert pm.graph is graph and set(graph) == {7}
    BorderType(pm, visualize=False, verbose=False).get_all_borders()
    consistent(pm)


def test_seam_precheck_allows_different_outliers_on_each_side():
    v, f, patches = strips(2)
    fitter = SurfaceFitter(v, f)
    first = np.tile([0., 0., 1.], (100, 1))
    second = first.copy()
    first[:8] = [1., 0., 0.]
    second[-8:] = [1., 0., 0.]
    samples = (np.zeros((100, 3)), first, second)
    assert fitter.accepts_seam(samples)
    assert fitter.accepts_seam(samples, 'Plane', np.array([0., 0., 1., 0.]))


def test_coherent_crease_is_preserved_within_the_joint_fit_normal_tolerance():
    angle = np.deg2rad(34.)
    theta = np.arange(24) * (2 * np.pi / 24)
    radial = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
    axis = np.array([0., 0., 1.])
    points = radial + axis
    cylinder = dict(type='Cylinder', params=np.r_[0., 0., 0., axis, 1.])
    cone = dict(type='Cone', params=np.r_[0., 0., 1. - 1. / np.tan(angle), axis, angle])
    samples = (points, radial, radial * np.cos(angle) - axis * np.sin(angle))

    v, f, _ = strips(2)
    assert SurfaceFitter(v, f).accepts_seam(samples)
    assert SurfaceFitter.has_supported_crease(samples, cylinder, cone)
    assert not SurfaceFitter.has_supported_crease(samples, cylinder, cylinder)


def test_small_constituent_is_not_hidden_by_union_inlier_rate():
    v, f, _ = strips(40)
    # Last strip bends slightly; its tiny face count must not be swallowed.
    v[-2:, 2] = .4
    fitter = SurfaceFitter(v, f)
    params = np.array([0., 0., 1., 0.])
    small = [39, 79]
    assert fitter.score('Plane', params, np.arange(len(f))) > .9
    assert not fitter.accepts('Plane', params, small, np.arange(len(f)))


def test_real_terminal_vsa_refines_only_unknown_and_synchronizes_graph():
    x, y = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7), indexing='ij')
    v = np.c_[x.ravel(), y.ravel(), (.7*x*y).ravel()]
    f = []
    for i in range(6):
        for j in range(6):
            a = i*7+j
            f.extend([[a, a+7, a+1], [a+1, a+7, a+8]])
    v = np.vstack((v, [[3, 0, 0], [4, 0, 0], [3, 1, 0]]))
    f = np.vstack((f, [[49, 50, 51]]))
    original = f.copy()
    pm = PatchMesh(v, f, {4: np.arange(72), 12: [72]})
    graph = pm.graph
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_patch_type()
    assert graph.nodes[4]['type'] == 'Others' and graph.nodes[12]['type'] == 'Plane'
    params = graph.nodes[12]['params'].copy()
    np.random.seed(5)
    assert bt.refine_unfitted_patches(max_proxies=4, max_iters=10) == 1
    assert pm.graph is graph and 4 not in graph
    assert graph.nodes[12]['f'] == [72] and graph.nodes[12]['type'] == 'Plane'
    np.testing.assert_array_equal(graph.nodes[12]['params'], params)
    np.testing.assert_array_equal(f, original)
    consistent(pm)


def test_small_first_queue_and_unchanged_failure_cache():
    v, f, _ = strips(6)
    pm = PatchMesh(v, f, {0: [0, 1, 6, 7], 1: [2, 8], 2: [3, 4, 5, 9, 10, 11]})
    bt = BorderType(pm, visualize=False, verbose=False)
    for _, node in pm.graph.nodes(data=True):
        node.update(type='Others', params=[], fit_rate=0., fitted_version=0)
    calls = []
    class Reject:
        threshold = .9
        def accepts_seam(self, *args): return True
        def score(self, *args): return 0.
        def fit(self, ids, **kwargs):
            calls.append(tuple(ids))
            return dict(type='Others', params=[], fit_rate=0.)
    bt._surface_fitter = Reject()
    bt.combine_patches_by_fitting()
    assert calls[0] == (0, 1, 2, 6, 7, 8) and len(calls) == 2
    assert bt.combine_patches_by_fitting()['attempts'] == 0
    consistent(pm)


def test_opt_in_small_concave_closure_is_detected_without_erasing_cut_line():
    from pathlib import Path

    from patch_segment.core import pre_split
    from utils.mesh_utils import read_triangle_mesh

    mesh_path = (Path(__file__).resolve().parents[1] / 'example_data' / 'selected' /
                 '00024082_de448e53313b4faa9dff2245_trimesh_049.obj')
    v, f = read_triangle_mesh(mesh_path)
    patches, _, _ = pre_split(
        v, f, use_vsa=False, verbose=False,
        feature_angle_degrees=83, primitive_fit_threshold=.95,
    )
    pm = PatchMesh(v, f, patches)
    bt = BorderType(pm, visualize=False, verbose=False, fit_threshold=.95)
    bt.get_patch_type(); bt.get_all_borders()

    graph = pm.graph
    stats = bt.small_concave_patch_candidates(.03)

    assert stats['candidates'][0]['source'] == 3
    assert stats['candidates'][0]['target'] == 6
    assert graph.edges[3, 4]['border_type'] == 2
    assert 4 not in stats['candidates'][0]['fallback_targets']
    assert stats['candidates'][0]['area_ratio'] == pytest.approx(.029990984911109048)
    assert pm.graph is graph and 3 in pm.graph
    assert pm.graph.edges[3, 6]['border_type'] == 1
    consistent(pm)


@pytest.mark.parametrize('protected', [False, True])
def test_fragment_label_suppression_runs_after_cut_partition_only(protected):
    from cutting.hierarchical import _suppress_fragment_labels

    part = dict(f=np.zeros((6, 3), dtype=int), patch={2: [0, 1], 7: [2, 3, 4, 5]})
    stats = _suppress_fragment_labels(
        part, np.arange(10, 16),
        (dict(source_faces=np.array([10, 11]),
              target_faces=[np.array([99]), np.array([12, 13, 14, 15])]),),
        protected_faces=np.array([protected, False, False, False, False, False]),
    )
    if protected:
        assert stats == dict(candidates=1, applied=0, moved_faces=0)
        assert part['patch'] == {2: [0, 1], 7: [2, 3, 4, 5]}
    else:
        assert stats == dict(candidates=1, applied=1, moved_faces=2)
        assert part['patch'] == {7: [0, 1, 2, 3, 4, 5]}


def test_00023792_keeps_convex_cylinder_wall_and_cap_separate():
    from pathlib import Path
    from utils.mesh_utils import read_triangle_mesh

    path = (Path(__file__).resolve().parents[1] / 'example_data' / 'selected' /
            '00023792_30c31f050d2c40139e9b36ca_trimesh_001.obj')
    v, f = read_triangle_mesh(path)
    parts = hierarchical.mesh_segment(
        v, f, visualize=False, visualize_selection=False, verbose=False,
        pre_split_angle_degrees=83, primitive_fit_threshold=.95,
        terminal_fit_threshold=.97, max_fragment_area_ratio=.03,
    )
    assert sorted(len(part['patch']) for part in parts) == [1, 1, 2, 2, 5]
    assert sorted(len(faces) for part in parts for faces in part['patch'].values()) == [
        919, 932, 933, 1034, 2404, 3188, 3591, 3591, 5445, 5445, 12650,
    ]


def test_crease_guard_retains_box_faces_and_nonadjacent_patches():
    mesh = trimesh.creation.box()
    patches, _, _ = core.pre_split(np.asarray(mesh.vertices), np.asarray(mesh.faces), verbose=False)
    pm = PatchMesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), patches)
    bt = BorderType(pm, visualize=False, verbose=False)
    stats = bt.combine_patches_by_fitting()
    assert len(pm.graph) == 6 and stats['rejected_seams'] == 12
    assert all(v == 0 for k, v in bt._surface_fitter.calls.items() if k != 'Plane')
    consistent(pm)
    v = np.array([[0.,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0]])
    pm = PatchMesh(v, np.array([[0,1,2],[3,4,5]]), [[0],[1]])
    BorderType(pm, visualize=False, verbose=False).combine_patches_by_fitting()
    assert len(pm.graph) == 2


def test_vsa_preserves_winding_handles_open_disconnected_and_zero_error():
    v, f, _ = strips(3)
    original = f.copy()
    np.random.seed(5)
    vsa = core.VSA(v, f, proxy_num=20, max_iters=20)
    labels, parts = vsa.iteration(verbose=False)
    assert len(parts) == 1 and vsa.last_proxy_count == 1 and vsa.last_error == 0
    with pytest.raises(ValueError, match='face count'):
        vsa.partition.initial_proxy_random(len(f) + 1)
    np.testing.assert_array_equal(f, original)
    assert np.all(vsa.partition.f_f_adjacency >= -1)
    # No fake connection to face zero across an open boundary.
    assert (vsa.partition.f_f_adjacency == -1).any()
    vv = np.vstack([v, v+[0,3,0]])
    ff = np.vstack([f, f+len(v)])
    labels, parts = core.VSA(vv, ff, proxy_num=1, max_iters=3).iteration(verbose=False)
    assert len(parts) == 2 and np.all(labels >= 0)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(ff)))


@pytest.mark.parametrize('norme', [0, 1])
def test_vsa_respects_proxy_bound_on_curved_open_mesh(norme):
    x, y = np.meshgrid(np.linspace(-1,1,7), np.linspace(-1,1,7), indexing='ij')
    v = np.c_[x.ravel(), y.ravel(), (.7*x*y).ravel()]
    f = []
    for i in range(6):
        for j in range(6):
            a=i*7+j;f.extend([[a,a+7,a+1],[a+1,a+7,a+8]])
    f=np.asarray(f);saved=f.copy()
    vsa=core.VSA(v,f,proxy_num=4,max_iters=10,norme=norme)
    labels,parts=vsa.iteration(verbose=False)
    assert 1 < len(parts) <= 4 and vsa.last_proxy_count <= 4
    assert np.isfinite(vsa.last_error) and (labels >= 0).all()
    np.testing.assert_array_equal(f,saved)


@pytest.mark.parametrize('coarse_concave,new_concave',
                         [(True,False),(False,False),(False,True)])
def test_terminal_vsa_does_not_restart_cuts(coarse_concave,new_concave,monkeypatch):
    v,f,patches=strips(2)
    events=[];prompts=[]
    class Borders:
        def __init__(self,pm,**kwargs): self.patch_mesh=pm;self.refined=False
        def get_patch_type(self):
            events.append('coarse-fit')
            nx.set_node_attributes(self.patch_mesh.graph,'Others','type')
        def get_all_borders(self):
            nx.set_edge_attributes(self.patch_mesh.graph,
                                    1 if (new_concave if self.refined else coarse_concave) else 3,
                                    'border_type')
        def combine_patches_by_fitting(self,visualize): events.append('coarse-merge')
        def refine_unfitted_patches(self,**kwargs):
            assert kwargs==dict(visualize=False,max_proxies=7,max_iters=3)
            events.append('vsa-merge');self.refined=True
            return 1
        def cut_by_concave_border(self): events.append('closed-cut'); return False, []
        def cut_by_concave_curve(self): events.append('curve-cut'); return False, []
    monkeypatch.setattr(hierarchical,'BorderType',Borders)
    def answer(prompt):
        prompts.append(prompt)
        pytest.fail(f'Cut scheduling must not request input: {prompt}')
    parts=hierarchical.mesh_segment(v,f,patch2f=patches,visualize=False,verbose=False,
                                   input_fn=answer,vsa_max_proxies=7,vsa_max_iters=3)
    assert events == (['coarse-fit','coarse-merge']
                      + (['closed-cut','curve-cut'] if coarse_concave else [])
                      + ([] if coarse_concave else ['vsa-merge']))
    assert not prompts
    np.testing.assert_array_equal(parts[0]['f'],f)


@pytest.mark.parametrize('norme', [0, 1])
def test_vsa_reuses_growth_without_changing_legacy_rounds(norme):
    # Open, disconnected curved regions exercise component seeds and heap ties.
    x, y = np.meshgrid(np.linspace(-1., 1., 7), np.linspace(-1., 1., 7), indexing='ij')
    vertices = np.c_[x.ravel(), y.ravel(), (.7*x*y).ravel()]
    faces = []
    for i in range(6):
        for j in range(6):
            a = i*7+j
            faces.extend([[a, a+7, a+1], [a+1, a+7, a+8]])
    v = np.vstack([vertices, vertices + [3., 0., 1.]])
    f = np.vstack([faces, np.asarray(faces) + len(vertices)])
    saved_v, saved_f = v.copy(), f.copy()
    state = np.random.get_state()
    try:
        np.random.seed(13)
        replay_state = np.random.get_state()
        reference = core.VSA(v, f, proxy_num=6, max_iters=8, norme=norme)
        expected = []
        seeds, previous = None, None
        # Reference path retains the original uncached public insertion helper.
        for _ in range(reference.max_iters):
            if seeds is None:
                labels, seeds = reference.partition.initial_partition(1, norme)
            else:
                labels, seeds = reference.partition.insert_proxy(seeds, norme)
            centers, normals = reference.proxy.new_proxy(labels, len(seeds), norme)
            error = reference.distance.distance_error(labels, centers, normals, norme)
            expected.append((np.asarray(seeds).copy(), labels.copy(), centers.copy(), normals.copy(), error))
            if error <= np.finfo(float).eps or len(seeds) >= reference.proxy_num:
                break
            if previous is not None:
                delta = abs(error-previous)
                if (delta/max(abs(previous), np.finfo(float).tiny) < reference.iter_diff_radio_threhold
                        and delta < reference.iter_diff_threhold):
                    break
            previous = error
        reference_random = np.random.get_state()
        np.random.set_state(replay_state)
        optimized = core.VSA(v, f, proxy_num=6, max_iters=8, norme=norme)
        grows, rounds = [], []
        grow = optimized.partition.region_growing_triangle_initialized
        error_function = optimized.distance.distance_error

        def record_grow(seeds, *args, **kwargs):
            grows.append(np.asarray(seeds).copy())
            return grow(seeds, *args, **kwargs)

        def record_error(labels, centers, normals, mode):
            error = error_function(labels, centers, normals, mode)
            rounds.append((grows[-1].copy(), labels.copy(), centers.copy(), normals.copy(), error))
            return error

        optimized.partition.region_growing_triangle_initialized = record_grow
        optimized.distance.distance_error = record_error
        result, clusters = optimized.iteration(verbose=False)
        assert len(expected) > 1 and len(grows) == len(rounds) == len(expected)
        for actual, original in zip(rounds, expected):
            for actual_value, original_value in zip(actual, original):
                np.testing.assert_array_equal(actual_value, original_value)
        best = min(expected, key=lambda item: item[-1])
        np.testing.assert_array_equal(result, best[1])
        assert clusters == reference.partition.partition_to_cluster(best[1])
        assert optimized.last_error == best[-1]
        assert optimized.last_proxy_count == len(np.unique(best[1]))
        actual_random = np.random.get_state()
        np.testing.assert_array_equal(actual_random[1], reference_random[1])
        assert actual_random[0] == reference_random[0] and actual_random[2:] == reference_random[2:]
        np.testing.assert_array_equal(v, saved_v)
        np.testing.assert_array_equal(f, saved_f)
    finally:
        np.random.set_state(state)
