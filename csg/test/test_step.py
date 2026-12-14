"""Geometry and round-trip tests for optional STEP export."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from csg.csg_reconstruction import csg_contains, csg_to_brep, export_csg
from csg.csg_core import step
from csg.csg_core.candidates import _fit_periodic_bspline


requires_ocp = pytest.mark.skipif(
    importlib.util.find_spec("OCP") is None, reason="optional cadquery-ocp-novtk is not installed"
)


def box(center=(0, 0, 0), size=(2, 2, 2), **extra):
    return {"op": "CUBE", "parameters": {
        "center": center, "size": size, "rotation": np.eye(3).tolist(), **extra,
    }}


def volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    properties = GProp_GProps()
    error = BRepGProp.VolumePropertiesGK_s(shape, properties, 1e-9, False, True)
    assert error >= 0, "CAD volume integration failed"
    return properties.Mass()


def read_step(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    reader.SetSystemLengthUnit(1.0)
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    assert reader.TransferRoots() > 0
    return reader.OneShape()


def contains(shape, points):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON
    from OCP.gp import gp_Pnt

    classifiers = [BRepClass3d_SolidClassifier(solid) for solid in step._solids(step._ocp(), shape)]
    inside = np.zeros(len(points), dtype=bool)
    for index, point in enumerate(points):
        for classifier in classifiers:
            classifier.Perform(gp_Pnt(*point), 1e-7)
            if classifier.State() in {TopAbs_IN, TopAbs_ON}:
                inside[index] = True
                break
    return inside


@requires_ocp
def test_rim_fillet_and_countersink_keep_analytic_step_surfaces(tmp_path):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_FACE

    body = {"op": "RIM_FILLET_EXTRUSION", "parameters": {
        "axis_point": [0, 0, 0], "axis": [0, 0, 1], "extent": [0, 1],
        "basis": [[1, 0], [0, 1], [0, 0]], "profile_centers": [[-1, 0], [1, 0]],
        "profile_radii": [0.75, 0.75], "rim_radius": 0.2,
    }}
    bore = {"op": "REVOLVED_PROFILE", "parameters": {
        "axis_point": [0, 0, 0], "axis": [0, 0, 1],
        "profile": [[0, -0.01], [0.2, -0.01], [0.2, 0.75], [0.4, 1.01], [0, 1.01]],
    }}
    model = {"op": "DIFFERENCE", "children": [body, bore]}
    points = np.array([[0, 0.69, 0.01], [0, 0.55, 0.01], [0, 0.69, 0.5],
                       [0.3, 0, 0.5], [0.3, 0, 0.98], [0, 0, 0.5]])
    expected = [False, True, True, True, False, False]
    assert csg_contains(model, points).tolist() == expected
    shape = read_step(export_csg(model, tmp_path / "features.step"))
    assert contains(shape, points).tolist() == expected
    api = step._ocp()
    faces = api.TopExp_Explorer(shape, TopAbs_FACE)
    surfaces = set()
    while faces.More():
        surface = BRepAdaptor_Surface(api.TopoDS.Face_s(faces.Current()))
        surfaces.add(surface.GetType().name)
        faces.Next()
    assert {"GeomAbs_Cylinder", "GeomAbs_Cone", "GeomAbs_Torus"} <= surfaces


def test_openscad_rounds_and_arcs_retain_geometric_parameters(tmp_path):
    basis = {"axis_point": [0, 0, 0], "axis": [0, 0, 1], "extent": [0, 1],
             "basis": [[1, 0], [0, 1], [0, 0]]}
    body = {"op": "RIM_FILLET_EXTRUSION", "parameters": {
        **basis, "profile_centers": [[-1, 0], [1, 0]],
        "profile_radii": [0.75, 0.5], "rim_radius": 0.2,
    }}
    cutter = {"op": "EXTRUSION", "parameters": {
        **basis, "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "profile_segments": [[[0, 0], [1, 0]], [[1, 0], [1.5, 0.5], [1, 1]],
                             [[1, 1], [0, 1]], [[0, 1], [0, 0]]],
    }}
    model = {"op": "DIFFERENCE", "children": [body, cutter]}
    source = export_csg(model, tmp_path / "features.scad").read_text()
    assert "polyhedron" not in source
    assert "f=0.2" in source and "hull()" in source
    assert source.count("rotate_extrude") == 2
    assert "linear_extrude" in source and "sweep=180" in source


def test_openscad_recognizes_sampled_cylinders_and_evaluates_splines(tmp_path):
    frame = {"axis_point": [0, 0, 0], "axis": [0, 0, 1], "extent": [0, 1],
             "basis": [[1, 0], [0, 1], [0, 0]]}
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    node = {"op": "EXTRUSION", "parameters": {**frame, "polygon": ring.tolist()}}
    source = export_csg(node, tmp_path / "circle.scad").read_text()
    assert "cylinder(h=1" in source and "polygon(" not in source

    node["parameters"]["polygon"] = ring[::16].tolist()
    source = export_csg(node, tmp_path / "square.scad").read_text()
    assert "square(" in source and "cylinder(" not in source

    source = export_csg(spline_node(reverse=True), tmp_path / "spline.scad").read_text()
    assert "function sketch_spline_point(" in source and "controls=" in source
    assert "polygon(points=[[" not in source


def spline_node(reverse=False):
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radii = 1 + 0.22 * np.cos(3 * angles)
    profile = np.column_stack((radii * np.cos(angles), 0.75 * radii * np.sin(angles)))
    if reverse:
        profile = profile[::-1]
    spline = _fit_periodic_bspline(profile)
    return {"op": "SPLINE_EXTRUSION", "parameters": {
        "axis_point": [0, 0, 0], "axis": [0, 0, 1], "extent": [0, 2],
        "basis": [[1, 0], [0, 1], [0, 0]], "polygon": spline["sampled_profile"], **spline,
    }}


def test_openscad_export_does_not_load_ocp(tmp_path, monkeypatch):
    def unavailable():
        raise AssertionError("OpenSCAD must not load the optional STEP backend")

    monkeypatch.setattr(step, "_ocp", unavailable)
    path = export_csg({"op": "SPHERE", "parameters": {"center": [0, 0, 0], "radius": 1}},
                      tmp_path / "model.scad")
    assert "sphere(r=1)" in path.read_text(encoding="utf8")
    with pytest.raises(ValueError, match="unsupported output format"):
        export_csg(box(), tmp_path / "model.stl")


def test_openscad_export_preserves_shared_box_face_coordinates(tmp_path):
    angles = [0, 0, 0]
    right = box(center=(34.41416311264038, 0, 0), size=(43.98312854766846, 2, 1), euler_xyz_degrees=angles)
    left = box(center=(6.211299419403076, 0, 0), size=(12.422598838806152, 2, 2), euler_xyz_degrees=angles)
    path = export_csg({"op": "UNION", "children": [right, left]}, tmp_path / "joint.scad")
    source = path.read_text(encoding="utf8")
    for node in (right, left):
        params = node["parameters"]
        assert f"translate([{params['center'][0]}," in source
        assert f"cube([{params['size'][0]}," in source


@requires_ocp
def test_obj_export_fuses_touching_solids_and_rejects_empty_output(tmp_path):
    import trimesh

    path = tmp_path / "joint.obj"
    left = box()
    right = box(center=(2, 0, 0), size=(2, 2, 1))
    export_csg({"op": "UNION", "children": [left, right]}, path)
    mesh = trimesh.load_mesh(path)
    assert mesh.is_volume
    assert mesh.body_count == 1
    assert mesh.volume == pytest.approx(12.0)
    with pytest.raises(ValueError, match="no watertight OBJ"):
        export_csg({"op": "EMPTY"}, path)
    assert trimesh.load_mesh(path).volume == pytest.approx(12.0)


@requires_ocp
def test_obj_export_retries_tessellation_from_validated_step(tmp_path, monkeypatch):
    import trimesh

    from csg.csg_core import mesh

    node = box()
    direct_shape = csg_to_brep(node)
    monkeypatch.setattr(mesh, "_brep_candidates", lambda *args, **kwargs: [(direct_shape, {})])
    triangulate = mesh._triangulate

    def reject_direct_shape(shape, *args):
        if shape is direct_shape:
            return None
        return triangulate(shape, *args)

    monkeypatch.setattr(mesh, "_triangulate", reject_direct_shape)
    diagnostics = {}
    path = export_csg(node, tmp_path / "model.obj", diagnostics=diagnostics)
    exported = trimesh.load_mesh(path)
    assert exported.is_volume and exported.volume == pytest.approx(8.0)
    assert diagnostics["mesh_backend"] == "validated_step_roundtrip_tessellation"
    assert list(tmp_path.iterdir()) == [path]


@requires_ocp
def test_obj_export_uses_scad_spline_profile_by_default(tmp_path):
    import trimesh

    node = spline_node()
    # SCAD uses this stored polygon even when a separate exact spline exists.
    node["parameters"]["polygon"] = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
    scad = export_csg(node, tmp_path / "profile.scad")
    assert "polygon(points=[[-1, -1], [1, -1], [1, 1], [-1, 1]])" in scad.read_text()
    obj = export_csg(node, tmp_path / "profile.obj")
    mesh = trimesh.load_mesh(obj)
    assert mesh.is_volume and mesh.volume == pytest.approx(8.0)


def test_missing_ocp_has_installation_hint(monkeypatch):
    def unavailable(name):
        raise ModuleNotFoundError(name)

    step._ocp.cache_clear()
    monkeypatch.setattr(step, "import_module", unavailable)
    with pytest.raises(ImportError, match="requirements-step.txt"):
        step._ocp()


@requires_ocp
@pytest.mark.parametrize("node,expected_volume", [
    (box(size=(2, 3, 4)), 24),
    ({"op": "CYLINDER", "parameters": {
        "axis_point": [1, 2, 3], "axis": [0, 1, 0], "extent": [-1, 2], "radius": 0.5,
    }}, np.pi * 0.25 * 3),
    ({"op": "CONE", "parameters": {
        "apex": [0, 0, 0], "axis": [0, 0, 1], "extent": [0, 2], "angle": np.arctan(0.5),
    }}, np.pi * 2 / 3),
    ({"op": "CONE", "parameters": {
        "apex": [0, 0, 0], "axis": [0, 0, 1], "extent": [1e-8, 2], "angle": np.arctan(0.5),
    }}, np.pi * 2 / 3),
    ({"op": "SPHERE", "parameters": {"center": [2, 3, 4], "radius": 1}}, 4 * np.pi / 3),
    ({"op": "TORUS", "parameters": {
        "center": [0, 0, 0], "axis": [0, 1, 0], "major_radius": 2, "minor_radius": 0.4,
    }}, 2 * np.pi**2 * 2 * 0.4**2),
    ({"op": "EXTRUSION", "parameters": {
        "axis_point": [2, 3, 4], "axis": [1, 0, 0], "extent": [-1, 2],
        "basis": [[0, 0], [1, 0], [0, 1]], "polygon": [[0, 0], [2, 0], [2, 1], [0, 1]],
    }}, 6),
    ({"op": "DRAFTED_EXTRUSION", "parameters": {
        "axis_point": [2, 3, 4], "axis": [1, 0, 0], "extent": [-1, 1],
        "basis": [[0, 0], [1, 0], [0, 1]], "polygon": [[0, 0], [2, 0], [0, 2]],
        "top_scale": 0.5, "top_offset": [0.2, -0.3],
    }}, 7 / 3),
])
def test_primitive_step_roundtrip(tmp_path, node, expected_volume):
    from OCP.BRepCheck import BRepCheck_Analyzer

    path = export_csg(node, tmp_path / f"{node['op']}.step")
    shape = read_step(path)
    assert BRepCheck_Analyzer(shape).IsValid()
    assert volume(shape) == pytest.approx(expected_volume, rel=1e-6)


@requires_ocp
@pytest.mark.parametrize("node,expected_volume", [
    ({"op": "UNION", "children": [box(center=(-3, 0, 0)), box(center=(3, 0, 0))]}, 16),
    ({"op": "DIFFERENCE", "children": [box(), box(size=(1, 1, 4))]}, 6),
    ({"op": "INTERSECTION", "children": [box(), box(center=(1, 0, 0))]}, 4),
    (box(clip_planes=[{"normal": [1, 1, 0], "point": [0, 0, 0]}]), 4),
    ({"op": "SPHERE", "parameters": {
        "center": [0, 0, 0], "radius": 1, "clip_bounds": [[-1, -1, 0], [1, 1, 1]],
    }}, 2 * np.pi / 3),
    ({"op": "INNER_TORUS", "parameters": {
        "center": [0, 0, 0], "axis": [0, 0, 1], "extent": [-0.4, 0.4],
        "major_radius": 2, "minor_radius": 0.4,
    }}, None),
])
def test_boolean_and_clipping_occupancy(tmp_path, node, expected_volume):
    shape = read_step(export_csg(node, tmp_path / "boolean.stp"))
    if expected_volume is not None:
        assert volume(shape) == pytest.approx(expected_volume, rel=1e-6)
    points = np.random.default_rng(42).uniform(-4, 4, size=(2000, 3))
    assert np.array_equal(contains(shape, points), csg_contains(node, points))
    from csg.test.verify_step_success import shape_contains_grid

    axes = [np.linspace(-4, 4, 13)] * 3
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    assert np.array_equal(shape_contains_grid(shape, axes, 2 / 3), contains(shape, grid))


@requires_ocp
def test_bspline_straight_span_exports_an_analytic_side_plane():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from primitive_fitting.spline_extrusion import extrusion_parameters, fit_closed_bspline_with_line

    profile = fit_closed_bspline_with_line(
        [[-1., 0.], [-.8, .7], [0., 1.], [.8, .7], [1., 0.]], [0., -1.], 0.
    )
    params = extrusion_parameters(profile, [0., 0., 0.], [0., 0., 1.], np.eye(3)[:, :2], [0., 2.])
    shape = csg_to_brep({"op": "SPLINE_EXTRUSION", "parameters": params})
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    walls = 0
    while explorer.More():
        surface = BRepAdaptor_Surface(TopoDS.Face_s(explorer.Current()))
        if surface.GetType() == GeomAbs_Plane:
            plane = surface.Plane()
            if abs(plane.Axis().Direction().Y()) > 1. - 1e-12:
                assert abs(plane.Location().Y()) < 1e-12
                walls += 1
        explorer.Next()
    assert walls == 1


@requires_ocp
@pytest.mark.parametrize("reverse", [False, True])
def test_bspline_geometry_and_polygon_compatibility(tmp_path, reverse):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_BSplineCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    node = spline_node(reverse)
    smooth = read_step(export_csg(node, tmp_path / "smooth.step"))
    explorer = TopExp_Explorer(smooth, TopAbs_EDGE)
    has_bspline = False
    while explorer.More():
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()))
        has_bspline |= curve.GetType() == GeomAbs_BSplineCurve
        explorer.Next()
    assert has_bspline, "STEP must preserve the fitted parameter curve"
    polygon = read_step(export_csg(node, tmp_path / "polygon.step", spline_mode="polygon"))
    points = np.random.default_rng(8).uniform([-1.5, -1.5, -0.5], [1.5, 1.5, 2.5], (3000, 3))
    assert np.array_equal(contains(polygon, points), csg_contains(node, points))
    assert volume(smooth) == pytest.approx(volume(polygon), rel=0.002)
    # Independently integrate the fitted planar curve, including every knot
    # span. Default OCCT volume quadrature can be inaccurate on long splines.
    from scipy.integrate import quad
    from scipy.interpolate import splev

    p = node["parameters"]
    knots = p["spline_knots"]
    tck = (knots, p["spline_control_points"].T, p["spline_degree"])

    def integrand(u):
        x, y = splev(u, tck)
        dx, dy = splev(u, tck, der=1)
        return x * dy - y * dx

    expected_volume = abs(quad(integrand, 0, 1, epsabs=1e-10,
                               points=np.unique(knots[(knots > 0) & (knots < 1)]))[0])
    assert volume(smooth) == pytest.approx(expected_volume, rel=1e-6)
    for point in ([0, 0, 1], [0, 0, -1], [3, 0, 1]):
        assert contains(smooth, [point])[0] == csg_contains(node, [point])[0]


@requires_ocp
def test_rotated_box_and_euler_fallback(tmp_path):
    from scipy.spatial.transform import Rotation

    angles = [17, -28, 41]
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    node = box(center=[1, -2, 3], size=[2, 3, 4], euler_xyz_degrees=angles)
    node["parameters"]["rotation"] = rotation.tolist()
    points = np.random.default_rng(31).uniform(-5, 5, (2000, 3))
    expected = csg_contains(node, points)
    for use_euler in (False, True):
        parameters = dict(node["parameters"])
        if use_euler:
            parameters.pop("rotation")
        shape = read_step(export_csg({"op": "CUBE", "parameters": parameters},
                                    tmp_path / f"rotated_{use_euler}.step"))
        assert volume(shape) == pytest.approx(24, rel=1e-6)
        assert np.array_equal(contains(shape, points), expected)


@requires_ocp
def test_empty_result_and_unknown_operations(tmp_path):
    assert not step._solids(step._ocp(), csg_to_brep({"op": "EMPTY"}))
    path = tmp_path / "empty.step"
    with pytest.raises(ValueError, match="empty CSG"):
        export_csg({"op": "DIFFERENCE", "children": [box(), box()]}, path)
    assert not path.exists()
    with pytest.raises(ValueError, match="unsupported CSG operation"):
        csg_to_brep({"op": "UNKNOWN", "parameters": {}})


@requires_ocp
@pytest.mark.parametrize("existing", [False, True])
def test_failed_roundtrip_preserves_destination(tmp_path, monkeypatch, existing):
    path = tmp_path / "model.step"
    original = b"previous user file"
    if existing:
        path.write_bytes(original)

    def invalid_roundtrip(api, temporary_path, expected_solids):
        assert temporary_path.is_file()
        assert expected_solids == 1
        raise ValueError("STEP round trip produced an invalid B-rep")

    monkeypatch.setattr(step, "_validate_step_file", invalid_roundtrip)
    with pytest.raises(ValueError, match="invalid B-rep"):
        export_csg(box(), path)
    if existing:
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not list(tmp_path.iterdir())


@requires_ocp
def test_00141097_step_roundtrip_and_stepped_holes(tmp_path):
    from csg.test.verify_step_success import validate_model

    path = Path(
        "example_data/final/ply/"
        "00141097_57222034e4b08229a097b208_trimesh_010/gt.ply"
    )
    if not path.is_file():
        pytest.skip(f"example data not available: {path}")
    report = validate_model(path, tmp_path, [24, 48])
    assert report["passed"], report
    assert report["before"]["solids"] == report["roundtrip"]["solids"] == 1
    assert all(grid["step_ir_iou"] == 1 for grid in report["voxel_checks"])
    assert report["step_boundary_correctness"] > 0.995
    assert len(report["through_hole_checks"]) == 3
