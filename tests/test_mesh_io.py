import numpy as np
import openmesh as om

from utils.mesh_utils import read_triangle_mesh, split


def test_read_triangle_mesh_ignores_obj_vertex_color_records(tmp_path, capfd):
    mesh_path = tmp_path / 'vertex_colors.obj'
    mesh_path.write_text(
        'v 0 0 0\n'
        'v 1 0 0\n'
        'v 0 1 0\n'
        'vc 1 0 0 1\n'
        'vc 0 1 0 1\n'
        'vc 0 0 1 1\n'
        'f 1 2 3\n',
        encoding='utf8',
    )

    vertices, faces = read_triangle_mesh(mesh_path)

    np.testing.assert_array_equal(vertices, [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    np.testing.assert_array_equal(faces, [[0, 1, 2]])
    assert capfd.readouterr() == ('', '')


def test_split_respects_cut_edges_and_disconnected_faces():
    vertices = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.],
        [3., 0., 0.], [4., 0., 0.], [3., 1., 0.],
    ])
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    mesh = om.TriMesh(vertices, faces)
    shared_edge = next(
        edge_id for edge_id, edge in enumerate(np.asarray(mesh.ev_indices()))
        if set(edge) == {1, 2}
    )

    assert split(mesh, ()) == [[0, 1], [2]]
    assert split(mesh, (shared_edge,)) == [[0], [1], [2]]
