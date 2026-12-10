import numpy as np
import pytest
import trimesh

from csg.csg_core.refinement import refine_csg_with_mesh
from csg.csg_core.prismatic import component_footprint_envelopes, component_section_hypotheses
from csg.csg_core.shared_patches import _section_occupancy, refine_component_csg, split_component_patches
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


def test_shared_patch_splits_distinct_supports_without_duplicating_faces():
    mesh = trimesh.creation.box()
    mesh.visual.face_colors = np.tile([11, 23, 47, 255], (len(mesh.faces), 1))
    split, count = split_component_patches(mesh)
    assert count == 5
    assert np.array_equal(split.triangles, mesh.triangles)
    assert len(np.unique(split.visual.face_colors, axis=0)) == 6
    assert len(np.unique(mesh.visual.face_colors, axis=0)) == 1


def test_component_sections_recover_a_step_and_keep_a_correct_fresh_baseline():
    source = trimesh.voxel.ops.multibox([[0, 0, 0], [1, 0, 0], [0, 0, 1]], remove_internal_faces=True)
    probes = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]], dtype=float)
    profiles = list(component_section_hypotheses(source))
    assert any(csg_contains(node, probes).tolist() == [True, True, True, False] for node in profiles)
    expected = {"op": "UNION", "children": [_box([0, 0, 0.5], [1, 1, 2]), _box([1, 0, 0], [1, 1, 1])]}
    refined, _ = refine_component_csg(expected, source)
    assert refined is expected
    axes = ([0, 1], [0], [0, 1])
    assert _section_occupancy(source, axes, 1).tolist() == [True, True, True, False]


def test_component_footprint_preserves_a_through_hole():
    pytest.importorskip("shapely", minversion="2")
    cells = [(x, y, 0) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)]
    source = trimesh.voxel.ops.multibox(cells, remove_internal_faces=True)
    probes = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0]], dtype=float)
    assert any(csg_contains(node, probes).tolist() == [False, True, True]
               for node in component_footprint_envelopes(source))
