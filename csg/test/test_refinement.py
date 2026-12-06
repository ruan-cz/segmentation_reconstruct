import numpy as np
import pytest
import trimesh

from csg.csg_core.refinement import refine_csg_with_mesh
from csg.csg_core.validation import csg_contains


pytest.importorskip("rtree")


def _box(center, size):
    return {"op": "CUBE", "parameters": {
        "center": center, "size": size, "rotation": np.eye(3).tolist(),
        "euler_xyz_degrees": [0, 0, 0],
    }}


def test_refinement_removes_an_unsupported_cutter_and_retains_a_true_one():
    outer = _box([0, 0, 0], [2, 2, 1])
    cutter = _box([0, 0, 0], [1, 1, 2])
    tree = {"op": "DIFFERENCE", "children": [outer, cutter]}
    solid = trimesh.creation.box(extents=[2, 2, 1])
    assert refine_csg_with_mesh(tree, solid) is outer

    cells = np.array([(x, y, 0) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)])
    ring = trimesh.voxel.ops.multibox(cells, remove_internal_faces=True)
    matching = {"op": "DIFFERENCE", "children": [_box([0, 0, 0], [3, 3, 1]), cutter]}
    assert refine_csg_with_mesh(matching, ring) is matching


def test_refinement_clips_real_overshoot_without_filling_a_concavity():
    cells = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    target = trimesh.voxel.ops.multibox(cells, remove_internal_faces=True)
    prediction = {"op": "UNION", "children": [
        _box([0, 0, 0], [1, 1, 5]),
        _box([0.5, 0, 0], [2, 1, 1]),
        _box([0, 0.5, 0], [1, 2, 1]),
    ]}
    refined = refine_csg_with_mesh(prediction, target)
    probes = np.vstack((cells, [[0, 0, -1], [1, 1, 0], [1, 0, 1]]))
    assert csg_contains(refined, probes).tolist() == [True] * 4 + [False] * 3


def test_refinement_recovers_thin_solid_when_fixed_boundary_offsets_cross_it():
    target = trimesh.creation.box(extents=[1., .5, .0004])
    original = _box([0., 0., 0.], [1., .5, .1])
    refined = refine_csg_with_mesh(original, target)
    assert refined is not original
    assert csg_contains(refined, [[0., 0., 0.], [0., 0., .005]]).tolist() == [True, False]
    matching = _box([0., 0., 0.], [1., .5, .0004])
    assert refine_csg_with_mesh(matching, target) is matching
