import numpy as np
import trimesh

from csg.csg_core.prismatic import layered_prismatic_hypothesis, prismatic_hypotheses
from csg.csg_core.validation import csg_contains


def test_prismatic_cap_retains_concavity_and_holes():
    indices = np.array([(i, j, 0) for i in range(4) for j in range(3)
                        if (i, j) not in {(1, 1), (3, 2)}])
    mesh = trimesh.voxel.ops.multibox(indices, remove_internal_faces=True)
    assert mesh.is_volume
    (ir, exact), = prismatic_hypotheses(mesh)
    assert exact
    assert ir["op"] == "DIFFERENCE"
    probes = np.array([[0, 1, 0], [1, 1, 0], [3, 2, 0], [3, 1, 0], [0, 1, 1]])
    assert csg_contains(ir, probes).tolist() == [True, False, False, True, False]


def test_taper_does_not_certify_exact_sweep():
    mesh = trimesh.creation.box(extents=[2.0, 2.0, 0.5])
    mesh.vertices[mesh.vertices[:, 2] > 0, :2] *= 0.8
    hypotheses = list(prismatic_hypotheses(mesh))
    assert hypotheses
    assert not any(exact for _, exact in hypotheses)


def test_direction_limit_keeps_the_dominant_cap_normal():
    profile = np.array([[0., 0.], [3., 0.], [0., 2.]])
    levels = np.linspace(0., 4., 11)
    vertices = np.vstack([np.column_stack((profile, np.full(3, h))) for h in levels])
    faces = [[0, 2, 1], [30, 31, 32]]
    for layer in range(len(levels) - 1):
        for first, second in ((0, 1), (1, 2), (2, 0)):
            a, b = 3 * layer + first, 3 * layer + second
            faces.extend([[a, b, b + 3], [a, b + 3, a + 3]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    assert mesh.is_volume
    (ir, exact), = prismatic_hypotheses(mesh, max_directions=1)
    assert exact and ir["op"] == "EXTRUSION"
    np.testing.assert_allclose(ir["parameters"]["axis"], [0., 0., 1.])


def test_layered_profile_keeps_steps_and_through_holes():
    cells = [(x, y, 0) for x in range(3) for y in range(3) if (x, y) != (1, 1)]
    cells.extend((0, y, 1) for y in range(3))
    mesh = trimesh.voxel.ops.multibox(np.asarray(cells), remove_internal_faces=True)
    mesh.apply_scale([1., 1., .1])
    ir = layered_prismatic_hypothesis(mesh)
    assert ir["op"] == "UNION" and len(ir["children"]) == 2
    probes = [[0., 1., .1], [2., 1., 0.], [1., 1., 0.], [2., 1., .1]]
    assert csg_contains(ir, probes).tolist() == [True, True, False, False]
