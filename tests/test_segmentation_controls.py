"""Behavior and diagnostic-control checks using real OpenMesh geometry."""

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

pytest.importorskip("openmesh", reason="segmentation requires OpenMesh (local py39 environment)")

import meshplot as mp
import networkx as nx

from cutting import cut, hierarchical
from patch_graph.patch_mesh import PatchMesh
from patch_segment import core


class Plot:
    def add_lines(self, *args, **kwargs):
        pass

    def add_points(self, *args, **kwargs):
        pass


@pytest.fixture
def plots(monkeypatch):
    calls = []

    def plot(*args, **kwargs):
        calls.append((args, kwargs))
        return Plot()

    monkeypatch.setattr(mp, "plot", plot)
    return calls


def assert_partition(clusters, count):
    indices = np.concatenate([np.asarray(c, dtype=int) for c in clusters])
    np.testing.assert_array_equal(np.sort(indices), np.arange(count))


def test_notebook_selection_plot_displays_completed_viewer_before_waiting(monkeypatch):
    events = []

    class Viewer:
        def __init__(self, settings):
            self._renderer = "renderer"

        def add_mesh(self, *args, **kwargs):
            events.append("mesh")

        def add_lines(self, *args, **kwargs):
            events.append("lines")

    monkeypatch.setattr(cut, "get_ipython", lambda: SimpleNamespace(kernel=object()), raising=False)
    monkeypatch.setattr(mp, "Viewer", Viewer)
    monkeypatch.setattr("IPython.display.display", lambda shown: events.append(("display", shown)))
    monkeypatch.setattr("time.sleep", lambda seconds: events.append(("sleep", seconds)))

    cut._show_selection_plot(
        np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
        np.array([[0, 1, 2]]), np.ones((1, 3)), [0, 1],
    )

    assert events == [
        "mesh", "lines", ("display", "renderer"), ("sleep", 0.5),
    ]


@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_pre_split_plot_and_text_controls_preserve_segmentation(kind, plots, capsys):
    mesh = (trimesh.creation.box() if kind == "box" else
            trimesh.creation.cylinder(radius=1, height=2, sections=16))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    quiet = core.pre_split(v.copy(), f.copy(), verbose=False)
    assert not plots
    assert capsys.readouterr().out == ""
    shown = core.pre_split(v.copy(), f.copy(), visualize=True, verbose=True)
    assert plots
    assert "regions" in capsys.readouterr().out
    assert_partition(quiet[0], len(f))
    for first, second in zip(quiet[0], shown[0]):
        np.testing.assert_array_equal(first, second)
    assert quiet[1] == shown[1]
    np.testing.assert_array_equal(quiet[2], shown[2])


def test_vsa_diagnostics_preserve_seeded_assignment(plots, capsys):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    outputs = []
    for visualize, verbose in ((False, False), (True, True)):
        np.random.seed(13)
        v, f = np.array(mesh.vertices), np.array(mesh.faces)
        outputs.append(core.VSA(v, f, max_iters=6).iteration(visualize, verbose=verbose))
        text = capsys.readouterr().out
        if not visualize:
            assert not plots
            assert text == ""
        else:
            assert plots
            assert text == ""  # Per-iteration diagnostics are disabled.
    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
    assert outputs[0][1] == outputs[1][1]
    assert_partition(list(outputs[0][1].values()), len(mesh.faces))


def test_vsa_writer_reuses_cluster_format(tmp_path):
    path = tmp_path / "clusters.txt"
    # The compatibility method accepts a dictionary and preserves its order.
    core.VSA.write_proxy_cluster(None, {7: [3, 1], 2: [0, 4]}, path)
    assert path.read_text() == "3 1 \n0 4 \n"


@pytest.mark.parametrize("kind", ["plane", "cylinder"])
def test_parameter_cut_visualization_preserves_real_geometry(kind, plots, capsys):
    mesh = trimesh.creation.box() if kind == "plane" else trimesh.creation.icosphere(subdivisions=2)
    outputs = []
    for show in (False, True):
        pm = PatchMesh(np.array(mesh.vertices), np.array(mesh.faces), [list(range(len(mesh.faces)))])
        cutter = (cut.PlaneCut if kind == "plane" else cut.CylinderCut)(pm, visualize=show, verbose=False)
        outputs.append(cutter.cut_by_plane([1, 0, 0, 0]) if kind == "plane" else
                       cutter.cut_by_cylinder(np.array([0., 0, 0, 0, 0, 1, .65])))
        if not show:
            assert not plots
        else:
            assert plots
    assert capsys.readouterr().out == ""
    # A cylinder through a sphere leaves two disconnected polar pieces.
    assert len(outputs[0]) == (2 if kind == 'plane' else 3)
    for quiet, shown in zip(*outputs):
        np.testing.assert_array_equal(quiet["v"], shown["v"])
        np.testing.assert_array_equal(quiet["f"], shown["f"])
        assert quiet["patch"] == shown["patch"]
        assert_partition(quiet["patch"], len(quiet["f"]))


@pytest.mark.parametrize("visualize", [False, True])
def test_hierarchical_keeps_hole_filling_disabled(visualize, plots, capsys):
    mesh = trimesh.creation.box()
    f = np.asarray(mesh.faces)[mesh.face_normals[:, 2] < .9].copy()
    parts = hierarchical.mesh_segment(
        np.array(mesh.vertices), f, patch2f=[list(range(len(f)))],
        visualize=visualize, verbose=False, input_fn=lambda prompt: "y",
    )
    assert len(parts) == 1 and len(parts[0]["f"]) == 10
    assert not trimesh.Trimesh(parts[0]["v"], parts[0]["f"], process=False).is_watertight
    np.testing.assert_array_equal(parts[0]['f'], f)
    assert_partition(parts[0]["patch"].values() if isinstance(parts[0]["patch"], dict)
                     else parts[0]["patch"], len(parts[0]["f"]))
    assert bool(plots) == visualize and capsys.readouterr().out == ""


@pytest.mark.parametrize("closed_cut", [False, True])
def test_part_controls_and_input_callback_are_forwarded(closed_cut, monkeypatch, plots, capsys):
    mesh = trimesh.creation.box()
    seen, prompts = [], []

    class Borders:
        def __init__(self, pm, **controls):
            self.patch_mesh = pm
            seen.append(controls)
            self.is_root = len(seen) == 1

        def get_patch_type(self):
            pass

        def get_all_borders(self):
            nx.set_edge_attributes(self.patch_mesh.graph, 2, 'border_type')
            if self.is_root:
                self.patch_mesh.graph.add_edge(0, 1, border_type=1)

        def combine_patches_by_fitting(self, visualize):
            assert visualize is False

        def cut_by_concave_border(self):
            return self.children() if closed_cut else (False, [])

        def cut_by_concave_curve(self):
            return self.children()

        def children(self):
            pm = self.patch_mesh
            return True, [{"v": pm.v + offset, "f": pm.f,
                           "patch": list(pm.patch2f.values())} for offset in (10, 20)]

    def answer(prompt):
        prompts.append(prompt)
        pytest.fail(f"Cut scheduling must not request input: {prompt}")

    monkeypatch.setattr(hierarchical, "BorderType", Borders)
    parts = hierarchical.mesh_segment(
        np.array(mesh.vertices), np.array(mesh.faces),
        patch2f=[list(range(len(mesh.faces)))], visualize=False, verbose=False,
        visualize_selection=False, input_fn=answer,
    )
    assert len(parts) == 2 and len(seen) == 3 and not prompts
    # Preserve the two existing strategies' depth-first visitation order.
    np.testing.assert_allclose([part["v"].mean() for part in parts],
                               [20, 10] if closed_cut else [10, 20])
    assert all(c == dict(visualize=False, verbose=False, visualize_selection=False,
                         input_fn=answer, surface_cut_backend='mesh',
                         parametric_fallback=True) for c in seen)
    assert not plots and capsys.readouterr().out == ""


def test_no_concavity_skips_cutting_and_input(monkeypatch, plots):
    mesh = trimesh.creation.box()
    v, f = np.array(mesh.vertices), np.array(mesh.faces)
    clusters, _, _ = core.pre_split(v, f, verbose=False)
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        pytest.fail(f'No concavity or hole filling: unexpected prompt {prompt}')

    def forbidden(*args):
        pytest.fail("No concave borders: neither cutting strategy should run")

    monkeypatch.setattr(hierarchical.BorderType, "cut_by_concave_border", forbidden)
    monkeypatch.setattr(hierarchical.BorderType, "cut_by_concave_curve", forbidden)
    parts = hierarchical.mesh_segment(v, f, patch2f=clusters, visualize=False,
                                      verbose=False, input_fn=answer)
    assert len(parts) == 1 and len(prompts) == 0
    np.testing.assert_array_equal(parts[0]["v"], v)
    np.testing.assert_array_equal(parts[0]["f"], f)
    assert not plots


def test_concave_part_tries_both_cut_methods_without_confirmation(monkeypatch, plots):
    mesh = trimesh.creation.box()
    calls, prompts = [], []

    class Borders:
        def __init__(self, pm, **controls):
            self.patch_mesh = pm

        def get_patch_type(self):
            pass

        def get_all_borders(self):
            self.patch_mesh.graph.add_edge(0, 1, border_type=1)

        def combine_patches_by_fitting(self, visualize):
            pass

        def cut_by_concave_border(self):
            calls.append("closed")
            return False, []

        def cut_by_concave_curve(self):
            calls.append("curve")
            return False, []

    def read(prompt):
        prompts.append(prompt)
        pytest.fail(f"Cut scheduling must not request input: {prompt}")

    monkeypatch.setattr(hierarchical, "BorderType", Borders)
    parts = hierarchical.mesh_segment(
        np.array(mesh.vertices), np.array(mesh.faces), patch2f=[list(range(len(mesh.faces)))],
        visualize=False, verbose=False, input_fn=read,
    )
    assert len(parts) == 1 and calls == ["closed", "curve"] and not prompts
    assert not plots


def test_cutting_has_no_fixed_depth_budget(monkeypatch, plots):
    mesh = trimesh.creation.box()
    states, prompts = [], []

    class Borders:
        def __init__(self, pm, **controls):
            self.patch_mesh = pm
            states.append(self)
            self.concave = len(states) <= 4

        def get_patch_type(self):
            pass

        def get_all_borders(self):
            nx.set_edge_attributes(self.patch_mesh.graph, 2, 'border_type')
            if self.concave:
                self.patch_mesh.graph.add_edge(0, 1, border_type=1)

        def combine_patches_by_fitting(self, visualize):
            pass

        def cut_by_concave_border(self):
            pm = self.patch_mesh
            return True, [{"v": pm.v, "f": pm.f, "patch": list(pm.patch2f.values())}]

    def read(prompt):
        prompts.append(prompt)
        pytest.fail(f"Automatic repeated cuts must not request input: {prompt}")

    monkeypatch.setattr(hierarchical, "BorderType", Borders)
    parts = hierarchical.mesh_segment(
        np.array(mesh.vertices), np.array(mesh.faces), patch2f=[list(range(len(mesh.faces)))],
        visualize=False, verbose=False, input_fn=read,
    )
    assert len(parts) == 1 and len(states) == 5 and not prompts
    assert not plots


@pytest.mark.parametrize("selected,kind", [(0, "Plane"), (1, "Cylinder")])
@pytest.mark.parametrize("selection_plot", [False, True])
def test_manual_reference_selection_stays_explicit(selected, kind, selection_plot, monkeypatch, plots, capsys):
    graph = nx.Graph()
    graph.add_node(0, type="Plane", params=np.array([0., 0, 1, 0]))
    graph.add_node(1, type="Cylinder", params=np.array([0., 0, 0, 0, 0, 1, 1]))
    graph.add_edge(0, 1, border_type=1, border_v=[[0, 1]])
    pm = SimpleNamespace(graph=graph, v=np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]),
                         f=np.array([[0, 1, 2]]), patch2f={0: [0], 1: [0]})
    chosen = []

    class Cutter:
        def __init__(self, model, **controls):
            assert controls == dict(verbose=False)

        def cut_from_to(self, operations, surface_type, params, reference_p_id=None, viz=False):
            assert operations == [(0, 1, [0, 1])]
            assert viz is False
            assert surface_type == kind
            assert reference_p_id == selected
            chosen.append((kind, params))
            return []

    def forbidden(*args, **kwargs):
        pytest.fail("An open guide must not dispatch to a global parameter cut")

    monkeypatch.setattr(cut, "SurfaceTracingCut", Cutter)
    monkeypatch.setattr(cut, "PlaneCut", forbidden)
    monkeypatch.setattr(cut, "CylinderCut", forbidden)
    answers = iter([str(selected)])
    passed, parts = cut.ConcaveCurveCut(
        pm, visualize=False, verbose=False, visualize_selection=selection_plot,
        input_fn=lambda prompt: next(answers),
    ).aggrete_all_borders()
    assert passed and parts == []
    assert chosen[0][0] == kind
    np.testing.assert_array_equal(chosen[0][1], graph.nodes[selected]["params"])
    assert bool(plots) == selection_plot
    assert "Line 0:" in capsys.readouterr().out  # Interaction text is not a debug log.


def test_concave_guides_keep_connected_right_angle(monkeypatch, capsys):
    graph = nx.Graph()
    for i in range(3):
        graph.add_node(i, type="Plane", params=np.array([0., 0., 1., 0.]))
    graph.add_edge(0, 1, border_type=1, border_v=[[0, 1]])
    graph.add_edge(1, 2, border_type=1, border_v=[[1, 2]])
    pm = SimpleNamespace(graph=graph, v=np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]),
                         f=np.array([[0, 1, 2]]), patch2f={0: [0], 1: [0], 2: [0]})
    operations = []

    class Tracer:
        def __init__(self, model, **controls):
            pass

        def cut_from_to(self, ops, surface_type, params, **controls):
            operations.extend(ops)
            return []

    monkeypatch.setattr(cut, "SurfaceTracingCut", Tracer)
    answers = iter(["0"])
    cut.ConcaveCurveCut(pm, visualize=False, verbose=False, visualize_selection=False,
                        input_fn=lambda _: next(answers)).aggrete_all_borders()
    assert operations == [(0, 2, [0, 1, 2])]
    assert capsys.readouterr().out.count("Line ") == 1


def test_certified_hole_lines_are_removed_and_candidates_renumbered(monkeypatch, capsys):
    graph = nx.Graph()
    for i in range(4):
        graph.add_node(i, type="Plane", params=np.array([0., 0., 1., 0.]))
    graph.add_edge(0, 1, border_type=1, border_v=[[0, 1]])
    graph.add_edge(2, 3, border_type=1, border_v=[[2, 3]])
    pm = SimpleNamespace(
        graph=graph,
        v=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]),
        f=np.array([[0, 1, 2], [1, 2, 3]]),
        patch2f={0: [0], 1: [0], 2: [1], 3: [1]},
    )

    from patch_graph import hole_features
    monkeypatch.setattr(
        hole_features, "line_hole_info",
        lambda _pm, line: (
            dict(type="blind", hole_id=7, evidence=["certified"])
            if line == [0, 1]
            else dict(type="unknown", hole_id=None, evidence=["not a hole"])
        ),
    )
    operations = []

    class Tracer:
        def __init__(self, model, **controls):
            pass

        def cut_from_to(self, ops, surface_type, params, **controls):
            operations.extend(ops)
            return []

    monkeypatch.setattr(cut, "SurfaceTracingCut", Tracer)
    answers = iter(["0"])
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    passed, parts = cut.ConcaveCurveCut(
        pm, visualize=False, verbose=True, visualize_selection=False,
        input_fn=answer,
    ).aggrete_all_borders()

    assert passed and parts == []
    assert operations == [(2, 3, [2, 3])]
    output = capsys.readouterr().out
    assert "Skip concave line 0: certified hole=blind" in output
    assert "Line 0: hole=unknown" in output
    assert all(not prompt.startswith("select line id") for prompt in prompts)


@pytest.mark.parametrize("kind", ["Plane", "Cylinder"])
def test_closed_guide_keeps_existing_parameter_dispatch(kind, monkeypatch):
    graph = nx.Graph()
    params = np.array([0., 0., 1., 0.] if kind == "Plane" else [0., 0., 0., 0., 0., 1., 1.])
    for i in (0, 1):
        graph.add_node(i, type=kind, params=params)
    graph.add_edge(0, 1, border_type=1, border_v=[[0, 1, 2, 0]])
    pm = SimpleNamespace(graph=graph, v=np.eye(3), f=np.array([[0, 1, 2]]), patch2f={0: [0], 1: [0]})
    calls = []

    class Cutter:
        def __init__(self, model, **controls):
            pass

        def cut_by_plane(self, values):
            calls.append("Plane")
            return []

        def cut_by_cylinder(self, values):
            calls.append("Cylinder")
            return []

    def forbidden(*args, **kwargs):
        pytest.fail("The open-curve change must not alter closed-guide dispatch")

    monkeypatch.setattr(cut, "PlaneCut", Cutter)
    monkeypatch.setattr(cut, "CylinderCut", Cutter)
    monkeypatch.setattr(cut, "SurfaceTracingCut", forbidden)
    answers = iter(["0", "0"])
    cut.ConcaveCurveCut(pm, visualize=False, verbose=False, visualize_selection=False,
                        input_fn=lambda _: next(answers)).aggrete_all_borders()
    assert calls == [kind]


@pytest.mark.parametrize("scale", [1., 1e-3])
@pytest.mark.parametrize("insert_intersections", [False, True])
@pytest.mark.parametrize("viz", [False, True])
def test_plane_tracing_preserves_mesh_area_and_face_partition(scale, insert_intersections, viz, plots, capsys):
    mesh = trimesh.creation.box(extents=[2, 2, 2])
    v, f = trimesh.remesh.subdivide(mesh.vertices, mesh.faces)
    guide = np.flatnonzero(np.isclose(v[:, 0], -1) & np.isclose(v[:, 2], 0))
    guide = guide[np.argsort(v[guide, 1])].tolist()
    if insert_intersections:
        v[np.isclose(v[:, 2], 0) & ~np.isclose(v[:, 0], -1), 2] = .1
    v *= scale
    original_v, original_f = v.copy(), f.copy()
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    parts = cut.PlaneTracingCut(pm, verbose=False).cut_from_to(
        [(guide[0], guide[-1], guide)], np.array([0., 0., 1., 0.]), viz=viz)
    assert len(parts) == 2
    assert all(len(part['f']) for part in parts)
    for part in parts:
        assert_partition(part['patch'], len(part['f']))
        assert trimesh.Trimesh(part['v'], part['f'], process=False).is_winding_consistent
    assert sum(trimesh.Trimesh(p['v'], p['f'], process=False).area for p in parts) == pytest.approx(mesh.area * scale**2)
    assert (sum(len(p['f']) for p in parts) > len(f)) == insert_intersections
    np.testing.assert_array_equal(v, original_v)
    np.testing.assert_array_equal(f, original_f)
    assert not plots and capsys.readouterr().out == ""


def test_plane_tracing_rejects_endpoint_outside_reference_plane():
    mesh = trimesh.creation.box()
    pm = PatchMesh(np.array(mesh.vertices), np.array(mesh.faces), {0: list(range(len(mesh.faces)))})
    with pytest.raises(ValueError, match="Both guide endpoints must lie"):
        cut.PlaneTracingCut(pm, verbose=False).cut_from_to([(0, 1, [0, 1])], np.array([0., 0., 1., 0.]))


@pytest.mark.parametrize("scale", [1., 1e-3])
@pytest.mark.parametrize("shape", ["thin_prism", "box_arc"])
@pytest.mark.parametrize("viz", [False, True])
def test_cylinder_tracing_splits_crossed_faces_and_preserves_geometry(scale, shape, viz, plots, capsys):
    # A thin prism brackets the cylinder on both caps. The old 0.05 tolerance
    # swallowed every vertex; the short ve/ev arcs also omitted face splitting.
    if shape == "thin_prism":
        profile = np.array([[1., 0.], [.999, .01], [1.001, .01]])
        v = np.array([[x, y, z] for y in [-.02, .02] for x, z in profile]) * scale
        f = np.array([[0, 2, 1], [3, 4, 5], [0, 3, 1], [1, 3, 4],
                      [1, 4, 2], [2, 4, 5], [2, 5, 0], [0, 5, 3]])
        guide = [0, 3]
    else:
        # Larger arcs exercise sampled vv/ve/ev reconstruction and prevent
        # re-entering already visited faces during the return trace.
        box = trimesh.creation.box(extents=[1., 2., 1.])
        box.apply_translation([.5, 0., .5])
        v, f = np.array(box.vertices)*scale, np.array(box.faces)
        guide = np.flatnonzero(np.isclose(v[:, 0], scale, atol=scale*1e-9) &
                               np.isclose(v[:, 2], 0., atol=scale*1e-9))
        guide = guide[np.argsort(v[guide, 1])].tolist()
    mesh = trimesh.Trimesh(v, f, process=False)
    mesh.fix_normals()
    f = np.array(mesh.faces)
    original_v, original_f = v.copy(), f.copy()
    pm = PatchMesh(v, f, {0: list(range(len(f)))})
    params = np.array([0., 0., 0., 0., 1., 0., scale])
    parts = cut.CylinderTracingCut(pm, verbose=False).cut_from_to([(guide[0], guide[-1], guide)], params, viz=viz)
    assert len(parts) == 2
    for part in parts:
        assert_partition(part['patch'], len(part['f']))
        result = trimesh.Trimesh(part['v'], part['f'], process=False)
        assert result.is_winding_consistent
        assert np.all(result.area_faces > 0)
        edges, counts = np.unique(np.sort(result.edges, axis=1), axis=0, return_counts=True)
        assert np.max(counts) <= 2
        boundary = nx.Graph()
        boundary.add_edges_from(edges[counts == 1])
        assert all(degree == 2 for _, degree in boundary.degree)
        boundary_vertices = part['v'][np.unique(edges[counts == 1])]
        np.testing.assert_allclose(np.linalg.norm(boundary_vertices[:, [0, 2]], axis=1),
                                   scale, rtol=1e-10)
    assert sum(trimesh.Trimesh(p['v'], p['f'], process=False).area for p in parts) == pytest.approx(mesh.area, rel=1e-12, abs=0.)
    assert sum(len(p['f']) for p in parts) > len(f)
    np.testing.assert_array_equal(v, original_v)
    np.testing.assert_array_equal(f, original_f)
    assert not plots and capsys.readouterr().out == ""


@pytest.mark.parametrize("scale", [1., 1e-3])
def test_cylinder_face_crossing_has_accurate_radial_residual(scale):
    import openmesh as om
    from geometry.geometry_computation import insection_cylinder_f_by_vert

    v = np.array([[1., 0., 0.], [.99, .1, 0.], [1.01, .1, 0.]]) * scale
    mesh = om.TriMesh(v, np.array([[0, 1, 2]]))
    params = np.array([0., 0., 0., 0., 0., 1., scale])
    result = insection_cylinder_f_by_vert(mesh, params, mesh.face_handle(0), v[0], 'V', 0,
                                         tolerance=scale*1e-7)
    assert result['type'] == 've'
    np.testing.assert_allclose(result['v_insert'], np.array([np.sqrt(.99), .1, 0.])*scale,
                               rtol=1e-13, atol=scale*1e-14)


@pytest.mark.parametrize("scale", [1., 1e-3])
def test_cylinder_face_sampling_uses_short_arc_across_angle_wrap(scale):
    import openmesh as om
    from geometry.geometry_computation import sample_from_cylinder_on_face
    from utils.mesh_utils import get_uv_from_normal

    axis = np.array([0., 0., 1.])
    u, v = get_uv_from_normal(axis)
    mesh = om.TriMesh(np.array([-2*u-v, -2*u+v, np.zeros(3)])*scale,
                      np.array([[0, 1, 2]]))
    point = lambda theta: scale * (np.cos(theta)*u + np.sin(theta)*v)
    params = np.r_[np.zeros(3), axis, scale]
    samples = sample_from_cylinder_on_face(mesh, params, 0, point(np.pi-.06),
                                          point(-np.pi+.06), scale*.02)
    assert samples is not None and len(samples) < 10
    assert np.all(samples @ u < -.99*scale)
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), scale, rtol=1e-13)


def test_seg_time_covers_preparation_and_finish_without_legacy_time(capsys):
    mesh = trimesh.creation.box()
    v, f = np.array(mesh.vertices), np.array(mesh.faces)
    patches, _, _ = core.pre_split(v, f, verbose=False)
    stats = {}
    def forbidden(prompt):
        pytest.fail(f'A fitted box must not request input: {prompt}')
    parts = hierarchical.mesh_segment(v, f, patch2f=patches, visualize=False,
                                      verbose=True, input_fn=forbidden, timing_stats=stats)
    assert len(parts) == 1
    expected = {'pipeline', 'prepare', 'mesh.patch', 'mesh.initialize', 'mesh.partition',
                'mesh.graph', 'fit.setup', 'fit.patches', 'fit.Plane', 'fit.merge',
                'borders', 'part.finish', 'holes', 'components'}
    assert expected <= stats['stages'].keys()
    assert 'vsa' not in stats['stages'] and 'boundary.regularize' not in stats['stages']
    timing_lines = [line for line in capsys.readouterr().out.splitlines() if 'TIME' in line]
    assert timing_lines and all(line.startswith('[SEG-TIME]') for line in timing_lines)
