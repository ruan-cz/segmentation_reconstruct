"""Joint circles and edge-connected output objects."""

import networkx as nx
import numpy as np
import pytest
import trimesh

pytest.importorskip('openmesh')
pytest.importorskip('triangle')

from cutting.components import face_components, split_objects
from cutting.cut import PlaneCut
from cutting.joint import JointSurfaceCut, PlaneEnvelope
from cutting.surface import ReferenceSurface, SurfaceCutError
from patch_graph.patch_mesh import PatchMesh
from primitive_fitting.parameters import named_parameters


def test_joint_retry_skips_same_failed_geometry_but_keeps_other_guide_order(monkeypatch):
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    cutter = JointSurfaceCut(PatchMesh(vertices, np.array([[0, 1, 2]]), {0: [0]}))
    start = dict(reference_patches=[0], guides=[[0, 1], [1, 2]],
                 support=ReferenceSurface('Plane', [0., 0., 1., 0.]))
    proposals = [start, dict(start, axis=[0, 0, 1]), dict(start, guides=start['guides'][::-1])]
    tried = []

    def reject(proposal, **options):
        tried.append(proposal)
        raise SurfaceCutError('no_joint_circle', 'trial failed')

    monkeypatch.setattr(cutter, 'candidates', lambda: proposals)
    monkeypatch.setattr(cutter, '_cut', reject)
    assert cutter.cut() == (False, [])
    assert len(tried) == 2 and len(cutter.stats['failures']) == 3


@pytest.mark.parametrize('envelope', [False, True])
def test_joint_circle_connects_separate_guides_instead_of_closing_each(envelope):
    angles = np.arange(16)*2*np.pi/16
    profile = np.c_[np.cos(angles), np.sin(angles)]
    if envelope:
        profile /= np.max(abs(profile), axis=1)[:, None]
    vertices = np.vstack([[[0., 0., 0.]], np.c_[profile, np.zeros(16)],
                          np.c_[2*profile, np.zeros(16)]])
    faces = []
    for i in range(16):
        a, b = 1+i, 1+(i+1) % 16
        faces.extend([[0, a, b], [a, a+16, b+16], [a, b+16, b]])
    faces = np.asarray(faces)
    pm = PatchMesh(vertices, faces, {0: list(range(len(faces)))})
    if envelope:
        support = PlaneEnvelope([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]], [-1.]*4)
    else:
        support = ReferenceSurface('Cylinder', [0., 0., 0., 0., 0., 1., 1.])
    guides = [[1, 2], [6, 5], [9, 10], [14, 13]]
    proposal = dict(reference_patches=[], support=support, guides=guides, rotated=envelope)
    cutter = JointSurfaceCut(pm, verbose=False)
    success, parts = cutter.cut(proposal)
    assert success and len(parts) == 2 and cutter.stats['guide_chains'] == 4
    assert cutter.stats['closed'] and cutter.stats['separating']
    assert sum(trimesh.Trimesh(p['v'], p['f'], process=False).area for p in parts) == pytest.approx(
        trimesh.Trimesh(vertices, faces, process=False).area)
    for part in parts:
        assert len(face_components(part['f'])) == 1
        assert trimesh.Trimesh(part['v'], part['f'], process=False).is_winding_consistent
        np.testing.assert_array_equal(np.sort(np.concatenate(part['patch'])), np.arange(len(part['f'])))
    np.testing.assert_array_equal(pm.v, vertices)
    np.testing.assert_array_equal(pm.f, faces)


def test_complementary_circles_cut_both_ends_without_isolating_reference_sheets():
    # An annular base with two raised sectors. Each of the two single loops
    # leaves the raised sectors attached through one end of the base. Their
    # raw union also isolates the two flat reference sectors as zero-volume
    # sheets; the solid partition must instead attach these to the base.
    vertices, faces, patches, lookup = [], [], {0: [], 1: [], 2: []}, {}
    def point(radius, sector, z):
        angle = (sector % 8)*np.pi/4
        return (radius*np.cos(angle), radius*np.sin(angle), float(z))
    def quad(points, normal, owner=2):
        ids = []
        for p in points:
            if p not in lookup:
                lookup[p] = len(vertices); vertices.append(p)
            ids.append(lookup[p])
        p = np.array(points)
        if np.dot(np.cross(p[1]-p[0], p[2]-p[0]), normal) < 0:
            ids.reverse()
        patches[owner].extend([len(faces), len(faces)+1])
        faces.extend([[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]])
    for i in range(8):
        raised = i in (0, 1, 4, 5)
        height = int(raised)
        ring = [point(1, i, height), point(2, i, height),
                point(2, i+1, height), point(1, i+1, height)]
        quad(ring, [0., 0., 1.], 2 if raised else (0 if i < 4 else 1))
        quad([point(1, i, -1), point(2, i, -1),
              point(2, i+1, -1), point(1, i+1, -1)], [0., 0., -1.])
        direction = np.array([np.cos((i+.5)*np.pi/4), np.sin((i+.5)*np.pi/4), 0.])
        for radius in (1, 2):
            for bottom, top in ([(-1, 0), (0, 1)] if raised else [(-1, 0)]):
                quad([point(radius, i, bottom), point(radius, i+1, bottom),
                      point(radius, i+1, top), point(radius, i, top)],
                     direction*(1 if radius == 2 else -1))
        if i % 2 == 0:
            angle = i*np.pi/4
            tangent = np.array([-np.sin(angle), np.cos(angle), 0.])
            quad([point(1, i, 0), point(2, i, 0), point(2, i, 1), point(1, i, 1)],
                 tangent*(-1 if raised else 1))
    vertices, faces = np.array(vertices), np.array(faces)
    pm = PatchMesh(vertices, faces, patches)
    guides = [[lookup[point(1, i, 0)], lookup[point(2, i, 0)]] for i in (0, 2, 4, 6)]
    proposal = dict(reference_patches=[0, 1], support=ReferenceSurface('Plane', [0., 0., 1., 0.]),
                    guides=guides, rotated=False)
    cutter = JointSurfaceCut(pm, verbose=False)
    success, parts = cutter.cut(proposal)
    assert success and len(parts) == 3
    assert cutter.stats['closure_mode'] == 'complementary' and cutter.stats['closed_circles'] == 2
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert sum(trimesh.Trimesh(p['v'], p['f'], process=False).area for p in parts) == pytest.approx(mesh.area)
    for part in parts:
        assert np.ptp(part['v'][:, 2]) >= 1.
        assert len(face_components(part['f'])) == 1
        assert trimesh.Trimesh(part['v'], part['f'], process=False).is_winding_consistent
        np.testing.assert_array_equal(np.sort(np.concatenate(part['patch'])), np.arange(len(part['f'])))
    # The base keeps both coplanar reference sectors; no face is discarded.
    assert sum(np.any(p['v'][:, 2] < 0) for p in parts) == 1
    assert sum(len(p['f']) for p in parts) == len(faces)


def test_components_separate_vertex_contacts_and_preserve_patch_ownership():
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                  [-1., 0., 0.], [0., -1., 0.], [0., 0., 1.], [1., 0., 1.]])
    f = np.array([[0, 1, 2], [0, 3, 4], [0, 5, 6]])
    parts = split_objects([dict(v=v, f=f, patch={2: [0, 2], 7: [1]},
                                source_faces=np.array([10, 11, 12]))])
    assert len(parts) == 3
    for source_id, (part, source) in enumerate(zip(parts, f), start=10):
        np.testing.assert_array_equal(part['v'][part['f'][0]], v[source])
        assert part['patch'] == [[0]]
        np.testing.assert_array_equal(part['source_faces'], [source_id])


def test_one_plane_cut_can_return_three_connected_objects():
    crossing = trimesh.creation.box()
    separate = trimesh.creation.box(); separate.apply_translation([2., 0., 2.])
    mesh = trimesh.util.concatenate([crossing, separate])
    pm = PatchMesh(np.array(mesh.vertices), np.array(mesh.faces), {0: list(range(len(mesh.faces)))})
    parts = PlaneCut(pm, visualize=False, verbose=False).cut_by_plane([0., 0., 1., 0.])
    assert len(parts) == 3
    assert all(len(face_components(part['f'])) == 1 for part in parts)
    assert sum(trimesh.Trimesh(p['v'], p['f'], process=False).area for p in parts) == pytest.approx(mesh.area)


def test_cylinder_support_equivalence_accepts_axis_gauge_and_rejects_other_radius():
    mesh = trimesh.creation.box()
    pm = PatchMesh(np.array(mesh.vertices), np.array(mesh.faces), {0: list(range(len(mesh.faces)))})
    cutter = JointSurfaceCut(pm, verbose=False)
    def node(values):
        return dict(type='Cylinder', params=named_parameters('Cylinder', values))
    first = node([0., 0., 0., 0., 0., 1., 1.])
    assert cutter._same_support(first, node([0., 0., 7., 0., 0., -1., 1.]))
    assert not cutter._same_support(first, node([0., 0., 7., 0., 0., -1., 1.1]))


def test_joint_mode_precedes_graph_cut_to_preserve_the_reference_family(monkeypatch):
    from types import SimpleNamespace
    from cutting import hierarchical, joint
    mesh = trimesh.creation.box()
    v, f = np.array(mesh.vertices), np.array(mesh.faces)
    events = []
    def prepare(v, f, *args):
        pm = PatchMesh(v, f, {0: list(range(len(f)))})
        if not events:
            pm.graph.add_edge(0, 1, border_type=1)
        def graph_cut():
            pytest.fail('Graph cutting must not scatter the root reference family')
        return dict(v=v, f=f, patch=pm.patch2f), SimpleNamespace(
            patch_mesh=pm, cut_by_concave_border=graph_cut)
    class Cutter:
        def __init__(self, pm, **kwargs):
            self.pm = pm; self.stats = {}
        def cut(self):
            events.append('joint')
            return True, [dict(v=self.pm.v+shift, f=f, patch={0: list(range(len(f)))})
                          for shift in (2., 4.)]
    monkeypatch.setattr(hierarchical, '_prepare_part', prepare)
    monkeypatch.setattr(joint, 'JointSurfaceCut', Cutter)
    stats = {}
    parts = hierarchical.mesh_segment(v, f, visualize=False, verbose=False,
                                     input_fn=lambda _: 'y', cut_mode='joint', timing_stats=stats)
    assert len(parts) == 2 and events == ['joint']
    assert stats['status'] == 'ok' and 'components' in stats['stages']


@pytest.mark.parametrize('special_success', [False, True])
def test_default_open_entry_checks_special_cases_each_time_before_manual_selection(special_success, monkeypatch, capsys):
    from types import SimpleNamespace
    from cutting import cut, joint
    from patch_graph.patch_mesh import BorderType

    events = []
    graph = nx.Graph()
    for p in (0, 1):
        graph.add_node(p, type='Plane', params=np.array([0., 0., 1., 0.]))
    graph.add_edge(0, 1, border_type=1, border_v=[[0, 1]])
    pm = SimpleNamespace(v=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                         f=np.array([[0, 1, 2]]), graph=graph, patch2f={0: [0], 1: [0]})
    result = [dict(v=pm.v, f=pm.f, patch=[[0]])]
    class Special:
        def __init__(self, pm, **kwargs):
            self.stats = dict(candidates=1 if special_success else 0)
        def cut(self):
            events.append('special')
            return special_success, result if special_success else []
    class Tracer:
        def __init__(self, pm, **kwargs): pass
        def cut_from_to(self, *args, **kwargs):
            events.append('tracing')
            return result
    def answer(prompt):
        events.append('select')
        return '0'
    monkeypatch.setattr(joint, 'JointSurfaceCut', Special)
    monkeypatch.setattr(cut, 'SurfaceTracingCut', Tracer)
    bt = BorderType(pm, visualize=False, verbose=False, visualize_selection=False, input_fn=answer)
    for _ in range(2):
        success, objects = bt.cut_by_concave_curve()
        assert success and objects is result
    assert events == (['special']*2 if special_success else ['special', 'select', 'tracing']*2)


@pytest.mark.parametrize('angles,paired,regular,accepted', [
    ([0., np.pi], False, True, False),
    ([0., np.pi/2, np.pi, 3*np.pi/2], True, True, True),
    ([0., .4*np.pi, np.pi, 1.5*np.pi], False, False, True),
])
def test_angular_spacing_is_a_priority_and_pairs_share_one_representative(angles, paired, regular, accepted):
    from types import SimpleNamespace
    vertices, guides, owners, edge_faces = [], [], [], {}
    for patch, angle in enumerate(angles):
        for offset in ((-.05, .05) if paired else (0.,)):
            a = len(vertices)
            vertices.extend([[np.cos(angle+offset), np.sin(angle+offset), z] for z in (0., 1.)])
            guides.append([a, a+1]); edge_faces[a, a+1] = [len(owners)]; owners.append(patch)
    pm = SimpleNamespace(v=np.array(vertices), f2patch=np.array(owners), _edge_faces=edge_faces)
    cutter = JointSurfaceCut(pm, verbose=False)
    pattern = cutter._angular_pattern(guides, set(range(len(angles))), np.array([0., 0., 1.]), np.zeros(3))
    assert (pattern is not None) == accepted
    if accepted:
        assert pattern['angular_count'] == len(angles)
        assert pattern['angular_regular'] == regular


def test_rotational_plane_axis_is_recovered_without_cylinders_after_rigid_transform():
    from types import SimpleNamespace
    from cutting.joint import _axis, _basis
    axis = _axis([1., 2., 3.]); basis = _basis(axis)
    origin = np.array([2., -3., 1.]); origin -= origin @ axis*axis
    normals = np.array([.6*axis+.8*(np.cos(a)*basis[:, 0]+np.sin(a)*basis[:, 1])
                        for a in np.arange(24)*2*np.pi/24])
    nodes = []
    for p, normal in enumerate(normals):
        sign = -1 if p % 3 == 0 else 1
        params = named_parameters('Plane', np.r_[normal, -4.-normal @ origin]*sign)
        nodes.append((p, dict(type='Plane', params=params)))
    pm = SimpleNamespace(v=np.array([origin+axis, origin-axis, origin+basis[:, 0]]))
    cutter = JointSurfaceCut(pm, verbose=False)
    axes = cutter._plane_axes(nodes)
    assert any(np.linalg.norm(a-axis) < 1e-9 and np.linalg.norm(o-origin) < 1e-8 for a, o in axes)
