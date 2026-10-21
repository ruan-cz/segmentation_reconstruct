"""Check global patch labels and the PLY/SEG face-order contract."""

import numpy as np
import pytest

pytest.importorskip("openmesh")

import trimesh

from utils.mesh_utils import colors, merge_segmented_objects, write_seg_file, write_seg_ply


def example_objects():
    # Coincident vertices/faces across objects must survive export independently.
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    f = np.array([[0, 1, 2], [2, 1, 0]])
    return [
        {"v": v.copy(), "f": f.copy(), "patch": {7: [1], 42: [0], 90: []}},
        {"v": v.copy(), "f": f.copy(), "patch": [[0], [1]]},
    ]


def test_export_preserves_geometry_face_order_and_global_patch_identity(tmp_path):
    objects = example_objects()
    v, f, ids = merge_segmented_objects(objects)
    np.testing.assert_array_equal(ids, [1, 0, 2, 3])
    np.testing.assert_array_equal(v, np.concatenate([obj["v"] for obj in objects]))
    np.testing.assert_array_equal(f, np.vstack([objects[0]["f"], objects[1]["f"] + 3]))
    # The merge must not mutate either object's local geometry or patch IDs.
    np.testing.assert_array_equal(objects[1]["f"], [[0, 1, 2], [2, 1, 0]])
    assert list(objects[0]["patch"]) == [7, 42, 90]
    output = tmp_path / "abc" / "model"
    ply_path, seg_path = output / "seg.ply", output / "seg.seg"
    write_seg_ply(v, f, ids, ply_path)
    assert ply_path.is_file() and not seg_path.exists()
    write_seg_file(ids, seg_path)
    assert seg_path.read_text().splitlines() == ["1", "0", "2", "3"]
    loaded = trimesh.load(str(ply_path), process=False)
    np.testing.assert_allclose(loaded.vertices, v)
    np.testing.assert_array_equal(loaded.faces, f)
    np.testing.assert_array_equal(loaded.visual.face_colors[:, :3],
                                  (colors[ids] * 255).astype(np.uint8))
    np.testing.assert_array_equal(np.loadtxt(seg_path, dtype=int), ids)


@pytest.mark.parametrize("patches", [
    [[0]],             # uncovered face
    [[0, 1], [1]],     # overlapping patches
    [[0, 0], [1]],     # repeated face inside a patch
    [[-1], [0]],       # negative face index
    [[0], [2]],        # face index out of range
    [[0.5], [1]],      # non-integer face index
])
def test_merge_rejects_invalid_patch_partition(patches):
    obj = example_objects()[0]
    obj["patch"] = patches
    with pytest.raises(ValueError):
        merge_segmented_objects([obj])


def test_merge_rejects_empty_objects():
    with pytest.raises(ValueError, match="No segmented faces"):
        merge_segmented_objects([])


def test_seg_writer_is_independent_of_palette_limit(tmp_path):
    ids = np.array([len(colors)])
    seg_path = tmp_path / "ids-only" / "seg.seg"
    write_seg_file(ids, seg_path)
    assert seg_path.read_text().strip() == str(len(colors))
    obj = example_objects()[0]
    ply_path = tmp_path / "seg.ply"
    with pytest.raises(ValueError, match="palette"):
        write_seg_ply(obj["v"], obj["f"][:1], ids, ply_path)
    assert not ply_path.exists()
