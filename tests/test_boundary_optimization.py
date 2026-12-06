"""Boundary quality against a known G1 seam, with geometry/topology guards."""
import numpy as np
import pytest

pytest.importorskip('openmesh')
from patch_graph.patch_mesh import PatchMesh, BorderType
from patch_graph.region_topology import signature
from patch_segment.boundary_optimization import (
    _is_g1_pair,
    merge_jagged_g1_components,
    optimize_boundaries,
    reconcile_surface_labels,
)


def transition(scale=1.):
    x, y = np.meshgrid(np.linspace(-.8, .8, 33), np.linspace(-1, 1, 21), indexing='ij')
    z = np.where(x <= 0, 0., 2-np.sqrt(4-x*x))
    v = np.c_[x.ravel(), y.ravel(), z.ravel()]*scale
    f = []
    for i in range(32):
        for j in range(20):
            a = i*21+j
            f.extend([[a,a+21,a+1], [a+1,a+21,a+22]])
    f = np.asarray(f)
    center = v[f].mean(1)/scale
    gt = np.where(center[:,0] <= 0, 10, 20)
    row = np.minimum(19, np.floor((center[:,1]+1)*10).astype(int))
    labels = np.where(center[:,0] <= np.where(row % 2, .075, -.075), 10, 20)
    pm = PatchMesh(v, f, {p: np.flatnonzero(labels==p).tolist() for p in (10,20)})
    pm.graph.nodes[10].update(type='Plane',params=np.array([0.,0.,1.,0.]),fit_rate=1.)
    pm.graph.nodes[20].update(type='Cylinder',params=np.array([0.,0.,2*scale,0.,1.,0.,2*scale]),fit_rate=1.)
    for _,node in pm.graph.nodes(data=True):
        node['fitted_version']=node['version']
    bt=BorderType(pm,visualize=False,verbose=False)
    return bt,gt


@pytest.mark.parametrize('scale',[1.,1e-3])
def test_g1_boundary_improves_gt_without_moving_mesh(scale):
    bt,gt=transition(scale)
    pm=bt.patch_mesh
    v,f=pm.v.copy(),pm.f.copy()
    initial=pm.f2patch.copy()
    topo={p:signature(f,ids) for p,ids in pm.patch2f.items()}
    graph=pm.graph
    stats=optimize_boundaries(bt,range(len(f)))
    assert stats['accepted']>0 and stats['energy_gain']>0 and stats['g1_pairs']>0
    # The endpoint triangles must now be correct too; a low global error can
    # hide an incorrect triangle at each extremity of the open seam.
    np.testing.assert_array_equal(pm.f2patch,gt)
    boundary_faces={ids[0] for ids in pm._edge_faces.values() if len(ids)==1}
    assert any(initial[fid]!=gt[fid] for fid in boundary_faces)
    assert stats['boundary_length_after']<stats['boundary_length_before']
    np.testing.assert_array_equal(pm.v,v)
    np.testing.assert_array_equal(pm.f,f)
    assert pm.graph is graph and set(pm.patch2f)=={10,20}
    for p,ids in pm.patch2f.items():
        assert signature(f,ids)==topo[p]
        assert pm.graph.nodes[p]['f']==ids
        np.testing.assert_array_equal(pm.f2patch[ids],p)


def test_g1_constraint_uses_fitted_normals_and_rejects_a_sharp_seam():
    bt, _ = transition()
    models = {p: dict(node) for p, node in bt.patch_mesh.graph.nodes(data=True)}
    points = np.c_[np.zeros(7), np.linspace(-1, 1, 7), np.zeros(7)]
    assert _is_g1_pair(models, 10, 20, points, 10.)

    sharp = {p: dict(node) for p, node in models.items()}
    sharp[20] = dict(sharp[20], params=np.array([0., 0., 2., 1., 0., 0., 2.]))
    assert not _is_g1_pair(sharp, 10, 20, points, 10.)


@pytest.mark.parametrize('rise, expected', [(0., [0, 0, 0, 0]), (.2, [0, 0, 1, 1])])
def test_cut_interface_reconciliation_requires_shared_surface_support(rise, expected):
    vertices = np.array([
        [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
        [1., 0., 0.], [2., 0., rise], [2., 1., rise], [1., 1., 0.],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    labels = np.array([0, 0, 1, 1])
    np.testing.assert_array_equal(reconcile_surface_labels(vertices, faces, labels, labels),
                                  expected)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])


def test_enclosed_triangle_at_a_cone_apex_keeps_the_cone_label():
    count = 12
    angle = np.arange(count) * (2*np.pi/count)
    ring = np.c_[np.cos(angle), np.sin(angle), np.ones(count)]
    vertices = np.vstack(([0., 0., 0.], ring, 2*ring))
    faces = []
    for i in range(count):
        a, b = i+1, (i+1) % count+1
        faces.extend([[0, b, a], [a, b, a+count], [b, b+count, a+count]])
    labels = np.ones(len(faces), dtype=int)
    labels[0] = 0
    fixed = reconcile_surface_labels(vertices, np.asarray(faces), labels, np.zeros_like(labels))
    np.testing.assert_array_equal(fixed, np.zeros_like(labels))


def test_connected_jagged_g1_seams_fall_back_to_one_spline(monkeypatch):
    x, y = np.meshgrid(np.linspace(-1, 1, 31), np.linspace(-1, 1, 21), indexing='ij')
    v = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    faces = []
    for i in range(30):
        for j in range(20):
            a = i*21+j
            faces.extend([[a, a+21, a+1], [a+1, a+21, a+22]])
    f = np.asarray(faces)
    centers = v[f].mean(axis=1)
    rows = np.minimum(19, np.floor((centers[:, 1]+1)*10).astype(int))
    left = -.35+np.where(rows % 2, .08, -.08)
    right = .35+np.where(rows % 2, -.08, .08)
    labels = np.where(centers[:, 0] < left, 10,
                      np.where(centers[:, 0] < right, 20, 30))
    pm = PatchMesh(v, f, {patch: np.flatnonzero(labels == patch).tolist()
                          for patch in (10, 20, 30)})
    for _, node in pm.graph.nodes(data=True):
        node.update(type='Plane', params=np.array([0., 0., 1., 0.]), fit_rate=1.)
        node['fitted_version'] = node['version']
    bt = BorderType(pm, visualize=False, verbose=False)
    bt.get_all_borders()

    class Fitting:
        @staticmethod
        def fit_spline(face_ids):
            return dict(type='SplineExtrusion', params={'mock': True}, fit_rate=.99)

        @staticmethod
        def score(kind, params, face_ids):
            return .99

    monkeypatch.setattr(bt, '_surface_fitter', Fitting(), raising=False)
    stats = merge_jagged_g1_components(bt)
    assert stats['candidate_seams'] == 2
    assert stats['merged_components'] == 1
    assert set(pm.patch2f) == {10}
    assert pm.graph.nodes[10]['type'] == 'SplineExtrusion'


def test_frozen_non_vsa_region_and_empty_allowed_set():
    bt,_=transition()
    pm=bt.patch_mesh
    initial=pm.f2patch.copy()
    assert optimize_boundaries(bt,[])['accepted']==0
    optimize_boundaries(bt,np.flatnonzero(initial==20))
    np.testing.assert_array_equal(pm.f2patch[initial==10],initial[initial==10])
    assert set(pm.patch2f)=={10,20} and all(pm.patch2f.values())


def test_existing_planar_circle_is_recovered_without_curvature_leaking_into_plane():
    radii = np.linspace(.2, 1.8, 25)
    angles = np.arange(48)*2*np.pi/48
    radius, angle = np.meshgrid(radii, angles, indexing='ij')
    z = np.where(radius <= 1., 0., np.sqrt(9-radius**2)-np.sqrt(8))
    v = np.c_[(radius*np.cos(angle)).ravel(), (radius*np.sin(angle)).ravel(), z.ravel()]
    faces, truth, initial = [], [], []
    for i in range(24):
        for j in range(48):
            a, b = i*48+j, i*48+(j+1) % 48
            c, d = (i+1)*48+j, (i+1)*48+(j+1) % 48
            faces.extend([[a, c, b], [b, c, d]])
            truth.extend([10 if i < 12 else 20]*2)
            jagged = 12+(1 if j % 2 else -1)
            initial.extend([10 if i < jagged else 20]*2)
    f, truth, initial = np.asarray(faces), np.asarray(truth), np.asarray(initial)
    pm = PatchMesh(v, f, {p: np.flatnonzero(initial == p).tolist() for p in (10, 20)})
    # Initial VSA support is slightly tilted/offset by curved contamination.
    pm.graph.nodes[10].update(type='Plane', params=np.array([3e-5, 3e-6, -1., -.0026]), fit_rate=1.)
    pm.graph.nodes[20].update(type='Sphere', params=np.array([0., 0., -np.sqrt(8), 3.]), fit_rate=1.)
    for _, node in pm.graph.nodes(data=True):
        node['fitted_version'] = node['version']
    bt = BorderType(pm, visualize=False, verbose=False)
    topology = {p: signature(f, ids) for p, ids in pm.patch2f.items()}
    stats = optimize_boundaries(bt, range(len(f)))
    assert stats['accepted'] > 0
    np.testing.assert_array_equal(pm.f2patch, truth)
    border = [edge for edge, owners in pm._edge_faces.items()
              if len(owners) == 2 and pm.f2patch[owners[0]] != pm.f2patch[owners[1]]]
    points = pm.v[np.unique(border)]
    assert len(points) == 48
    np.testing.assert_allclose(points[:, 2], 0., atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(points[:, :2], axis=1), 1., atol=1e-14)
    np.testing.assert_array_equal(pm.v, v)
    np.testing.assert_array_equal(pm.f, f)
    assert {p: signature(pm.f, ids) for p, ids in pm.patch2f.items()} == topology


def test_sharp_edge_faces_stay_fixed_and_open_boundary_geometry_is_preserved():
    bt,_=transition()
    pm=bt.patch_mesh
    initial=pm.f2patch.copy()
    frozen=set()
    # Use an actual folded mesh, retaining the same initial jagged partition.
    v=pm.v.copy()
    v[:,2]=np.maximum(v[:,0],0.)
    bt=BorderType(PatchMesh(v,pm.f.copy(),pm.patch2f),visualize=False,verbose=False)
    bt.get_patch_type()
    pm=bt.patch_mesh
    for edge,owners in pm._edge_faces.items():
        if len(owners)==2 and pm.f_normal[owners[0]]@pm.f_normal[owners[1]]<np.cos(np.deg2rad(35)):
            frozen.update(owners)
    before_v,before_f=pm.v.copy(),pm.f.copy()
    optimize_boundaries(bt,range(len(pm.f)))
    ids=sorted(frozen)
    np.testing.assert_array_equal(pm.f2patch[ids],initial[ids])
    np.testing.assert_array_equal(pm.v,before_v)
    np.testing.assert_array_equal(pm.f,before_f)


def test_three_region_junction_and_adjacency_stay_fixed():
    bt,_=transition()
    pm=bt.patch_mesh
    labels=pm.f2patch.copy()
    labels[(labels==20)&(pm.f_center[:,1]>0)]=30
    models={p:dict(node) for p,node in pm.graph.nodes(data=True)}
    pm.set_partition({p:np.flatnonzero(labels==p).tolist() for p in (10,20,30)})
    pm.construct_graph()
    for p,node in pm.graph.nodes(data=True):
        source=models[20 if p==30 else p]
        node.update(type=source['type'],params=source['params'])
    frozen=set()
    for vertex,ids in pm._vertex_faces.items():
        if len(set(labels[ids]))>2: frozen.update(ids)
    assert frozen
    adjacency=set(pm.graph.edges)
    optimize_boundaries(bt,range(len(pm.f)))
    np.testing.assert_array_equal(pm.f2patch[sorted(frozen)],labels[sorted(frozen)])
    assert set(pm.graph.edges)==adjacency


@pytest.mark.parametrize('scale',[1.,1e-3])
def test_seam_reaches_fixed_sharp_caps_without_endpoint_creep(scale):
    bt,truth=transition(scale)
    top=bt.patch_mesh
    count=len(top.v)
    bottom=top.v.copy()
    bottom[:,2]=-scale
    vertices=np.vstack([top.v,bottom])
    faces=top.f.tolist()+(top.f[:,::-1]+count).tolist()
    patches={p:list(ids) for p,ids in top.patch2f.items()}
    patches[70]=list(range(len(top.f),2*len(top.f)))
    for edge,owners in top._edge_faces.items():
        if len(owners)!=1:
            continue
        tri=top.f[owners[0]]
        a,b=next((int(a),int(b)) for a,b in zip(tri,np.roll(tri,-1))
                 if tuple(sorted((int(a),int(b))))==edge)
        center=(top.v[a]+top.v[b])/(2*scale)
        p=30 if np.isclose(center[1],-1) else 40 if np.isclose(center[1],1) else 50 if center[0]<0 else 60
        patches.setdefault(p,[]).extend([len(faces),len(faces)+1])
        faces.extend([[b,a,a+count],[b,a+count,b+count]])
    pm=PatchMesh(vertices,np.asarray(faces),patches)
    for p in (10,20):
        node=top.graph.nodes[p]
        pm.graph.nodes[p].update(type=node['type'],params=node['params'])
    for p in set(patches)-{10,20}:
        fid=patches[p][0]; normal=pm.f_normal[fid]
        pm.graph.nodes[p].update(type='Plane',params=np.r_[normal,-normal@pm.f_center[fid]])
    bt=BorderType(pm,visualize=False,verbose=False)
    before=pm.f2patch.copy()
    assert all(len(owners)==2 for owners in pm._edge_faces.values())
    # The formerly frozen vertices each meet two VSA labels and a fixed cap.
    assert any(len(set(before[ids]))==3 for ids in pm._vertex_faces.values())
    stats=optimize_boundaries(bt,range(len(top.f)))
    assert stats['accepted']>0
    np.testing.assert_array_equal(pm.f2patch[:len(top.f)],truth)
    np.testing.assert_array_equal(pm.f2patch[len(top.f):],before[len(top.f):])
    for a,b in (owners for owners in pm._edge_faces.values() if len(owners)==2):
        if pm.f_normal[a]@pm.f_normal[b]<np.cos(np.deg2rad(35)):
            assert pm.f2patch[a]!=pm.f2patch[b]


def test_refitted_support_straightens_24040_seams_without_erasing_patches(monkeypatch):
    """A curved VSA support becomes planar; its seam must use the new model."""
    from pathlib import Path

    from cutting.hierarchical import mesh_segment
    from patch_segment import boundary_optimization as optimization
    from patch_segment.core import pre_split
    from utils.mesh_utils import read_triangle_mesh

    mesh_path = (Path(__file__).resolve().parents[1] / 'example_data' / 'selected' /
                 '00024040_de448e53313b4faa9dff2245_trimesh_007.obj')
    v, f = read_triangle_mesh(mesh_path)
    original_v, original_f = v.copy(), f.copy()
    optimize = optimization.optimize_boundaries
    observations = []

    def inspect(bt, allowed_faces):
        pm = bt.patch_mesh
        initial = pm.f2patch.copy()
        geometry = pm.v.copy(), pm.f.copy()
        topology = {p: signature(pm.f, ids) for p, ids in pm.patch2f.items()}
        kinds = {p: node['type'] for p, node in pm.graph.nodes(data=True)}
        graph = pm.graph
        allowed_faces = np.asarray(list(allowed_faces), dtype=int)
        stats = optimize(bt, allowed_faces)
        assert pm.graph is graph and set(pm.patch2f) == set(kinds)
        np.testing.assert_array_equal(pm.v, geometry[0])
        np.testing.assert_array_equal(pm.f, geometry[1])
        fixed = np.ones(len(pm.f), dtype=bool)
        fixed[allowed_faces] = False
        np.testing.assert_array_equal(pm.f2patch[fixed], initial[fixed])
        assert {p: signature(pm.f, ids) for p, ids in pm.patch2f.items()} == topology
        assert any(kinds[p] == 'Cylinder' and node['type'] == 'Plane'
                   for p, node in pm.graph.nodes(data=True))
        smooth = []
        for a, b, edge in pm.graph.edges(data=True):
            if (edge['border_type'] != 3 or
                    {pm.graph.nodes[a]['type'], pm.graph.nodes[b]['type']} != {'Plane', 'Cylinder'}):
                continue
            quality = optimization._seam_quality(pm, a, b)
            assert quality['branches'] == 0 and quality['endpoints'] == 2
            assert quality['p95'] < 1e-3
            points = pm.v[np.unique(edge['mesh_edges'])]
            centered = points - points.mean(axis=0)
            _, _, directions = np.linalg.svd(centered, full_matrices=False)
            residual = centered - np.outer(centered @ directions[0], directions[0])
            assert np.linalg.norm(residual, axis=1).max() < 1e-6*np.linalg.norm(np.ptp(pm.v, axis=0))
            smooth.append((a, b))
        assert len(smooth) == 2
        observations.append(stats)
        return stats

    monkeypatch.setattr(optimization, 'optimize_boundaries', inspect)
    answers = iter(['0', '0', '1'])
    timings = {}
    random_state = np.random.get_state()
    try:
        np.random.seed(13)
        patches, _, _ = pre_split(v, f, use_vsa=False, verbose=False,
                                 feature_angle_degrees=83, primitive_fit_threshold=.95)
        parts = mesh_segment(
            v, f, patch2f=patches, visualize=False, verbose=False,
            visualize_selection=False, visualize_vsa=False, input_fn=lambda _: next(answers),
            pre_split_angle_degrees=83, primitive_fit_threshold=.95, terminal_fit_threshold=.97,
            timing_stats=timings,
        )
    finally:
        np.random.set_state(random_state)
    assert len(parts) == 3 and len(observations) == 1
    assert timings['stages']['boundary.curvature']['calls'] == 1
    assert timings['stages']['boundary.geometry']['calls'] == 1
    assert timings['stages']['boundary.labels']['calls'] == observations[0]['model_passes']
    np.testing.assert_array_equal(v, original_v)
    np.testing.assert_array_equal(f, original_f)
