import numpy as np

from utils.mesh_utils import read_triangle_mesh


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
