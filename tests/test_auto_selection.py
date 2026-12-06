from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

pytest.importorskip('openmesh')

from cutting.auto_selection import concave_face_pairs, rank_references, score_cut
from cutting.cut import ConcaveCurveCut, GraphCut, PlaneCut
from cutting.surface import SurfaceCutError, split_face_components
from patch_graph.patch_mesh import PatchMesh


def test_shared_patch_is_tried_first_for_each_supported_line():
    graph = nx.Graph()
    for patch in range(4):
        graph.add_node(patch, type='Plane', params=[0, 0, 1, 0])
    pm = SimpleNamespace(graph=graph, v=np.array([[0., 0., 0.], [1., 0., 0.],
                                                 [2., 0., 0.], [0., 1., 0.], [1., 1., 0.]]))
    candidates = rank_references(pm, [[0, 1, 2], [3, 4]],
                                 [[{0, 3}, {1, 3}], [{2, 3}]])
    assert candidates[:2] == [(0, 3, True), (1, 3, True)]
    assert all(not shared for _, _, shared in candidates[2:])


def test_auto_peels_the_simplest_child_and_rejects_splitting_a_hole(monkeypatch):
    v = np.array([[x, y, 0.] for x in range(5) for y in range(2)])
    f = np.array([triangle for a in range(0, 8, 2)
                  for triangle in ([a, a+2, a+1], [a+1, a+2, a+3])])
    pm = PatchMesh(v, f, {face: [face] for face in range(len(f))})
    guides = [[2, 3], [4, 5], [6, 7]]
    sources = np.arange(len(f))
    candidates = {}
    for line in guides:
        # A topological split across the marked seam, with real child ownership.
        seam = {tuple(line)}
        candidates[line[0]] = split_face_components(v, f, sources, pm, seam, seam)

    pairs = concave_face_pairs(pm, guides)
    outer = score_cut(pm, candidates[2], 0, pairs, concave_face_pairs(pm, [guides[0]]))
    middle = score_cut(pm, candidates[4], 0, pairs, concave_face_pairs(pm, [guides[1]]))
    assert outer[0] == 0 and middle[0] == 1 and outer < middle
    pm._hole_provenance = dict(features=[{'id': 0}],
                               face_hole_ids=[(0,) if i in (1, 2) else () for i in sources])
    with pytest.raises(SurfaceCutError, match='auto_split_hole'):
        score_cut(pm, candidates[2], 0, pairs, concave_face_pairs(pm, [guides[0]]))

    # The middle candidate is tried first, the first outer cut is rejected,
    # and the only admissible zero-concavity child peels off the opposite end.
    for _, node in pm.graph.nodes(data=True):
        node.update(type='Plane', params=[0, 0, 1, 0])
    monkeypatch.setattr('cutting.auto_selection.rank_references',
                        lambda *args: [(1, 0, True), (0, 0, True), (2, 0, False)])
    cutter = ConcaveCurveCut(pm, automatic=True, visualize=False, verbose=False,
                             input_fn=lambda prompt: pytest.fail(prompt))
    monkeypatch.setattr(cutter, '_cut_candidate',
                        lambda line, *args, **kwargs: (candidates[line[0]], {}))
    passed, children = cutter._select_automatically(guides, [[{0}]] * len(guides))
    assert passed and children is candidates[6]
    assert cutter.auto_selection_stats['rejected'] == {'auto_split_hole': 1}


def test_equally_simple_children_prefer_preserving_one_analytic_support():
    v = np.array([[x, y, 0.] for x in range(5) for y in range(2)])
    f = np.array([triangle for a in range(0, 8, 2)
                  for triangle in ([a, a+2, a+1], [a+1, a+2, a+3])])
    pm = PatchMesh(v, f, {0: [0, 1, 2], 1: [3, 4, 5], 2: [6], 3: [7]})
    pm.graph.nodes[0]['type'] = 'Plane'
    lines = [[2, 3], [6, 7]]
    pairs = concave_face_pairs(pm, lines)
    scores = []
    for line in lines:
        seam = {tuple(line)}
        children = split_face_components(v, f, np.arange(len(f)), pm, seam, seam)
        scores.append(score_cut(pm, children, 3, pairs, concave_face_pairs(pm, [line])))
    assert scores[0][:2] == scores[1][:2] == (0, 2)
    assert scores[0][2] == 1 and scores[1][2] == 0
    assert scores[1] < scores[0]


def test_graph_cut_rejects_new_sliver_before_returning_a_split(capsys):
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1e-6, 0.]])
    f = np.array([[0, 1, 2], [1, 0, 3]])
    pm = PatchMesh(v, f, {0: [0], 1: [1]})
    pm.graph.edges[0, 1].update(border_type=1, border_v=[[0, 1]])
    assert GraphCut(pm, verbose=True).result() == (False, [])
    assert 'auto_sliver' in capsys.readouterr().out


def test_closed_plane_cut_crosses_open_edges_without_aliasing_last_face():
    v = np.array([[-1., 0., 0.], [1., -1., 0.], [1., 1., 0.],
                  [2., 0., 0.], [3., -1., 0.], [3., 1., 0.]])
    f = np.array([[0, 1, 2], [3, 4, 5]])
    pm = PatchMesh(v, f, {0: [0], 1: [1]})
    children = PlaneCut(pm, visualize=False, verbose=False).cut_by_plane([1., 0., 0., 0.])
    counts = np.zeros(len(f))
    for child in children:
        triangles = child['v'][child['f']]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1) / 2
        np.add.at(counts, child['source_faces'], areas)
    np.testing.assert_allclose(counts, pm.f_area)
    assert sorted(len(child['f']) for child in children) == [1, 1, 2]
