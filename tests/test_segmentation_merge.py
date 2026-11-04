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


@pytest.mark.parametrize('coarse_concave,new_concave,expected_vsa,expected_prompts',
                         [(True,False,0,1),(False,False,1,0),(False,True,1,0)])
def test_terminal_vsa_does_not_restart_cuts(coarse_concave,new_concave,
                                                    expected_vsa,expected_prompts,monkeypatch):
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
        def cut_by_concave_border(self): pytest.fail('User declined')
    monkeypatch.setattr(hierarchical,'BorderType',Borders)
    def answer(prompt): prompts.append(prompt);return 'n'
    parts=hierarchical.mesh_segment(v,f,patch2f=patches,visualize=False,verbose=False,
                                   input_fn=answer,vsa_max_proxies=7,vsa_max_iters=3)
    assert events[:2]==['coarse-fit','coarse-merge']
    assert events.count('vsa-merge')==expected_vsa and len(prompts)==expected_prompts
    np.testing.assert_array_equal(parts[0]['f'],f)
