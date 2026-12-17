"""Reconstruct selected notebook #success models and validate STEP round trips.

Run from the repository root:
python -B -m csg.test.verify_step_success --output-dir example_results/step_validation
"""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from csg.csg_reconstruction import (
    classify_boolean_operations,
    csg_contains,
    csg_to_brep,
    export_csg,
    generate_primitive_candidates,
    reconstruct_csg_tree,
    validate_csg,
)
from csg.csg_core.validation import _mesh_contains_grid, _node_bounds


def shape_stats(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    properties = GProp_GProps()
    error = BRepGProp.VolumePropertiesGK_s(shape, properties, 1e-9, False, True)
    if error < 0:
        raise ValueError("CAD volume integration failed")
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    count = 0
    while explorer.More():
        count += 1
        explorer.Next()
    return {"valid": bool(BRepCheck_Analyzer(shape).IsValid()),
            "solids": count, "volume": float(properties.Mass())}


def read_step(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("STEP reader failed")
    reader.SetSystemLengthUnit(1.0)
    if reader.TransferRoots() < 1:
        raise ValueError("STEP has no transferable root")
    return reader.OneShape()


def shape_contains(shape, points):
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.Bnd import Bnd_Box
    from OCP.TopAbs import TopAbs_SOLID, TopAbs_IN, TopAbs_ON
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt

    inside = np.zeros(len(points), dtype=bool)
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solid = TopoDS.Solid_s(explorer.Current())
        bound = Bnd_Box()
        BRepBndLib.AddOptimal_s(solid, bound)
        bounds = np.asarray(bound.Get()).reshape(2, 3)
        indices = np.flatnonzero(
            ~inside & np.all((points >= bounds[0] - 1e-7) & (points <= bounds[1] + 1e-7), axis=1)
        )
        classifier = BRepClass3d_SolidClassifier(solid)
        for index in indices:
            classifier.Perform(gp_Pnt(*points[index]), 1e-7)
            inside[index] = classifier.State() in {TopAbs_IN, TopAbs_ON}
        explorer.Next()
    return inside


def iou(first, second):
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 1.0


def screw_recess_samples(results):
    """Feature probes below the analytic roof and on actual input walls.

    The 48-cell grid misses the thin cap between a sphere and a projected
    mesh trim. Include all four arms and the former outer cutter endpoints.
    """
    sphere = np.asarray(results[48]["fits"]["sphere"]["params"])
    center, radius = sphere[:3], sphere[3]
    points, expected = [], []
    for axis in range(2):
        for sign in (-1, 1):
            for radial in (.06, .08, .10, .12, .129, .130):
                for lateral in (-.01, 0, .01):
                    xy = np.zeros(2)
                    xy[axis], xy[1 - axis] = sign * radial, lateral
                    roof = center[2] + np.sqrt(radius**2 - np.sum((xy - center[:2])**2))
                    for depth in (1e-6, 1e-5, 1e-4, 5e-4, 1e-3):
                        points.append([*xy, roof - depth])
                        expected.append(False)
    roof_count = len(points)
    for patch_id in (3, 5, 13, 24, 22, 31, 42, 59, 40, 63, 16, 50, 58):
        patch = results[patch_id]["mesh"]
        indices = np.argsort(patch.area_faces)[-16:]
        for point, normal in zip(patch.triangles_center[indices], patch.face_normals[indices]):
            points.extend([point - 1e-5 * normal, point + 1e-5 * normal])
            expected.extend([True, False])
    return np.asarray(points), np.asarray(expected), roof_count


def check_openscad_preview(executable, source):
    """Exercise OpenCSG, including empty-tree warnings with exit status zero."""
    from PIL import Image

    output = source.parent / "openscad_preview.png"
    started = time.perf_counter()
    process = subprocess.run([
        str(executable), "-o", str(output), "--imgsize=900,900", "--autocenter", "--viewall", str(source),
    ], capture_output=True, text=True, timeout=180)
    log = process.stdout + process.stderr
    (source.parent / "openscad_preview.log").write_text(log, encoding="utf8")
    pixels = 0
    if process.returncode == 0 and output.is_file():
        rgb = np.asarray(Image.open(output).convert("RGB"), dtype=int)
        pixels = int(np.count_nonzero(np.max(np.abs(rgb - rgb[0, 0]), axis=2) > 30))
    passed = (process.returncode == 0 and pixels > 20
              and not any(message in log for message in (
                  "Aborting normalization", "empty tree", "ERROR:", "not a valid 2-manifold")))
    return {"passed": passed, "exit_code": process.returncode,
            "seconds": time.perf_counter() - started, "visible_pixels": pixels,
            "image": output.as_posix(), "log": log}


def shape_contains_grid(shape, axes, pitch):
    """Exact CAD ray columns; classify ambiguous/tangent columns pointwise."""
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.Bnd import Bnd_Box
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.IntCurveSurface import IntCurveSurface_Tangent
    from OCP.TopAbs import TopAbs_SOLID, TopAbs_IN, TopAbs_ON
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt, gp_Dir, gp_Lin

    xy = np.stack(np.meshgrid(axes[0], axes[1], indexing="ij"), axis=-1).reshape(-1, 2)
    occupancy = np.zeros((len(xy), len(axes[2])), dtype=bool)
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    direction = gp_Dir(0, 0, 1)
    while explorer.More():
        solid = TopoDS.Solid_s(explorer.Current())
        bound = Bnd_Box()
        BRepBndLib.AddOptimal_s(solid, bound)
        bounds = np.asarray(bound.Get()).reshape(2, 3)
        columns = np.flatnonzero(np.all((xy >= bounds[0, :2] - 1e-7)
                                        & (xy <= bounds[1, :2] + 1e-7), axis=1))
        ray = IntCurvesFace_ShapeIntersector()
        ray.Load(solid, 1e-7)
        classifier = BRepClass3d_SolidClassifier(solid)
        origin_z = bounds[0, 2] - pitch
        length = bounds[1, 2] - origin_z + pitch
        for column in columns:
            x, y = xy[column]
            ray.Perform(gp_Lin(gp_Pnt(x, y, origin_z), direction), 0, length)
            heights = np.sort([origin_z + ray.WParameter(i) for i in range(1, ray.NbPnt() + 1)])
            ambiguous = (not ray.IsDone() or len(heights) % 2 != 0
                         or any(ray.State(i) == TopAbs_ON or ray.Transition(i) == IntCurveSurface_Tangent
                                for i in range(1, ray.NbPnt() + 1))
                         or (len(heights) > 1 and np.any(np.diff(heights) <= 1e-7)))
            if ambiguous:
                indices = range(len(axes[2]))
                inside = np.zeros(len(axes[2]), dtype=bool)
            else:
                inside = np.searchsorted(heights, axes[2], side="right") % 2 == 1
                indices = np.flatnonzero(np.any(np.abs(axes[2][:, None] - heights) <= 1e-7, axis=1))
            for index in indices:
                classifier.Perform(gp_Pnt(x, y, axes[2][index]), 1e-7)
                inside[index] = classifier.State() in {TopAbs_IN, TopAbs_ON}
            occupancy[column] |= inside
        explorer.Next()
    return occupancy.reshape(-1)


def success_paths(notebook):
    nb = json.loads(notebook.read_text(encoding="utf8"))
    source = "".join(next(cell["source"] for cell in nb["cells"] if cell.get("id") == "configuration"))
    section = source.split("# success", 1)[1].split("# not consistent", 1)[0]
    # Current notebooks list sample names, older ones list full PLY paths.
    names = re.findall(r"""['"](\d{8}_\w+_trimesh_\d+)['"]""", section)
    if names:
        return [Path("example_data/final/ply") / name / "gt.ply" for name in names]
    return [Path(path) for path in re.findall(r"['\"]([^'\"]+/gt\.ply)['\"]", section)]


def validate_model(path, output_dir, resolutions):
    from csg.graph_construct import prepare_patch_graph

    started = time.perf_counter()
    name = path.parent.name
    print(f"{name}: reconstructing", flush=True)
    mesh, _, results, graph = prepare_patch_graph(path, min_faces=1)
    prepared_at = time.perf_counter()
    candidates = generate_primitive_candidates(results, graph, include_torus=True)
    candidates_at = time.perf_counter()
    classify_boolean_operations(candidates, results)
    ir, selected, search = reconstruct_csg_tree(candidates, results)
    reconstructed_at = time.perf_counter()
    reconstruction_validation = validate_csg(ir, selected, results, target_mesh=mesh)
    validated_at = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}.json").write_text(json.dumps(ir, indent=2), encoding="utf8")
    scad_path = export_csg(ir, output_dir / f"{name}.scad", seam_overlap=2e-5)
    scad_at = time.perf_counter()
    print(f"{name}: STEP export ({len(selected)} primitives)", flush=True)
    step_path = output_dir / f"{name}.step"
    step_error = None
    step_shape = None
    before = after = None
    relative_volume_error = None
    export_diagnostics = {}
    try:
        export_csg(ir, step_path, diagnostics=export_diagnostics)
        step_shape = read_step(step_path)
        after = shape_stats(step_shape)
        # Compare the actual candidate that was written, which may differ in
        # periodic seam/tolerance from csg_to_brep's first valid candidate.
        before = {"valid": export_diagnostics["brep_valid"], "solids": export_diagnostics["brep_solids"],
                  "volume": export_diagnostics["volume_before"],
                  "raw_gk_volume": export_diagnostics["raw_gk_volume_before"],
                  "volume_method": export_diagnostics["volume_method"]}
        after.update(raw_gk_volume=after["volume"], volume=export_diagnostics["volume_after"],
                     volume_method=export_diagnostics["volume_method"])
        relative_volume_error = abs(before["volume"] - after["volume"]) / max(abs(before["volume"]), 1e-12)
    except Exception as error:
        step_error = f"{type(error).__name__}: {error}"
        print(f"{name}: STEP FAILED: {step_error}", flush=True)
    exported_at = time.perf_counter()
    print(f"{name}: occupancy and boundary checks", flush=True)
    bounds = np.stack((np.minimum(mesh.bounds[0], _node_bounds(ir)[0]),
                       np.maximum(mesh.bounds[1], _node_bounds(ir)[1])))
    span = bounds[1] - bounds[0]
    lower = bounds[0] - 0.01 * span.max()
    upper = bounds[1] + 0.01 * span.max()
    grids = []
    for resolution in resolutions:
        pitch = float((upper - lower).max() / resolution)
        axes = [np.arange(lo + pitch / 2, hi, pitch) for lo, hi in zip(lower, upper)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        predicted = shape_contains_grid(step_shape, axes, pitch) if step_shape is not None else None
        ir_inside = csg_contains(ir, points)
        mesh_inside = _mesh_contains_grid(mesh, axes, pitch)
        grids.append({"resolution": resolution, "points": len(points),
                      "step_ir_iou": iou(predicted, ir_inside) if predicted is not None else None,
                      "step_mesh_iou": iou(predicted, mesh_inside) if predicted is not None else None,
                      "ir_mesh_iou": iou(ir_inside, mesh_inside),
                      "step_ir_disagreements": int(np.count_nonzero(predicted != ir_inside)) if predicted is not None else None})
    rng = np.random.default_rng(42)
    boundary_step = 0.0
    boundary_ir = 0.0
    total_area = 0.0
    offset = 0.001 * np.linalg.norm(mesh.extents)
    boundary_points = 0
    patch_boundaries = []
    for result in results:
        face_ids = np.asarray(result["face_id"], dtype=int)
        if len(face_ids) > 64:
            face_ids = rng.choice(face_ids, size=64, replace=False)
        centers = mesh.triangles_center[face_ids]
        normals = mesh.face_normals[face_ids]
        points = np.vstack((centers - offset * normals, centers + offset * normals))
        step_inside = shape_contains(step_shape, points) if step_shape is not None else None
        ir_inside = csg_contains(ir, points)
        count = len(centers)
        area = float(result["mesh"].area)
        if step_inside is not None:
            boundary_step += area * np.mean(step_inside[:count] & ~step_inside[count:])
        boundary_ir += area * np.mean(ir_inside[:count] & ~ir_inside[count:])
        total_area += area
        boundary_points += len(points)
        patch_boundaries.append({"patch_id": int(result["patch_index"]), "area": area,
                                 "samples": len(points),
                                 "ir_correctness": float(np.mean(ir_inside[:count] & ~ir_inside[count:])),
                                 "step_correctness": float(np.mean(step_inside[:count] & ~step_inside[count:]))
                                 if step_inside is not None else None})
    passed = (step_error is None and before["valid"] and after["valid"] and after["solids"] > 0
              and after["volume"] > 0
              and (relative_volume_error < 1e-6
                   or export_diagnostics.get("volume_method") == "converged_triangulation")
              and all(grid["step_ir_iou"] >= 0.995 for grid in grids))
    hole_checks = []
    if step_shape is not None and name.startswith("00025063"):
        for candidate in selected:
            if candidate.primitive_type != "CYLINDER" or candidate.operation != "SUBTRACT":
                continue
            origin = np.asarray(candidate.parameters["axis_point"])
            axis = np.asarray(candidate.parameters["axis"])
            axial = (mesh.vertices - origin) @ axis
            low, high = axial.min(), axial.max()
            stations = np.array([low - offset, low, low + offset, (low + high) / 2,
                                 high - offset, high, high + offset])
            points = origin + stations[:, None] * axis
            step_inside = shape_contains(step_shape, points)
            ir_inside = csg_contains(ir, points)
            hole_checks.append({"stations": stations.tolist(),
                                "step_occupied": step_inside.tolist(),
                                "ir_occupied": ir_inside.tolist()})
        passed = passed and bool(hole_checks) and all(
            not any(check["step_occupied"]) and not any(check["ir_occupied"])
            for check in hole_checks
        )
    elif step_shape is not None and name.startswith("00141097"):
        cutters = ir["children"][1]["children"]
        shallow = [node for node in cutters if node.get("patch_ids") in ([9], [17], [8])]
        # Dense centerlines plus samples immediately around each local mouth
        # and the diameter step detect thin caps missed by a voxel grid.
        stations = np.unique(np.concatenate((
            np.linspace(30.1625 - 0.01, 42.8625 + 0.01, 1001),
            np.array([30.1625, 36.5125, 42.8625])[:, None]
            + np.array([-0.01, 0.0, 0.01]),
        ), axis=None))
        for node in shallow:
            origin = np.asarray(node["parameters"]["axis_point"])
            points = np.column_stack((stations, np.full(len(stations), origin[1]),
                                      np.full(len(stations), origin[2])))
            step_inside = shape_contains(step_shape, points)
            ir_inside = csg_contains(ir, points)
            # The annulus between the small and large bores is material on
            # the shallow side and empty on the deep side of the shoulder.
            shoulder_points = np.array([
                [36.5125 - 0.01, origin[1] + 4.4, origin[2]],
                [36.5125 + 0.01, origin[1] + 4.4, origin[2]],
            ])
            step_shoulder = shape_contains(step_shape, shoulder_points)
            ir_shoulder = csg_contains(ir, shoulder_points)
            hole_checks.append({
                "patch_ids": node["patch_ids"], "centerline_samples": len(stations),
                "step_occupied_count": int(step_inside.sum()),
                "ir_occupied_count": int(ir_inside.sum()),
                "shoulder_points": shoulder_points.tolist(),
                "step_shoulder_occupied": step_shoulder.tolist(),
                "ir_shoulder_occupied": ir_shoulder.tolist(),
            })
        passed = passed and len(hole_checks) == 3 and all(
            check["step_occupied_count"] == check["ir_occupied_count"] == 0
            and check["step_shoulder_occupied"] == check["ir_shoulder_occupied"] == [True, False]
            for check in hole_checks
        )
    recess_checks = None
    if name.startswith("00024792"):
        probes, expected, roof_count = screw_recess_samples(results)
        ir_inside = csg_contains(ir, probes)
        step_inside = shape_contains(step_shape, probes) if step_shape is not None else None
        recess_checks = {
            "samples": len(probes), "roof_samples": roof_count,
            "roof_depths": [1e-6, 1e-5, 1e-4, 5e-4, 1e-3],
            "ir_roof_occupied": int(ir_inside[:roof_count].sum()),
            "ir_disagreements": int(np.count_nonzero(ir_inside != expected)),
            "step_roof_occupied": int(step_inside[:roof_count].sum()) if step_inside is not None else None,
            "step_disagreements": int(np.count_nonzero(step_inside != expected)) if step_inside is not None else None,
        }
        passed = passed and recess_checks["ir_disagreements"] == recess_checks["step_disagreements"] == 0
    return {"model": name, "input": path.as_posix(), "step": step_path.as_posix(),
            "scad": scad_path.as_posix(), "step_error": step_error,
            "step_diagnostics": export_diagnostics,
            "passed": bool(passed), "selected_types": dict(Counter(c.primitive_type for c in selected)),
            "patch_count": len(results), "candidate_count": len(candidates),
            "input_watertight": bool(mesh.is_watertight),
            "input_winding_consistent": bool(mesh.is_winding_consistent),
            "input_volume": float(mesh.volume),
            "reconstruction_validation": reconstruction_validation,
            "search": search, "before": before, "roundtrip": after,
            "roundtrip_relative_volume_error": relative_volume_error,
            "voxel_checks": grids, "boundary_sample_points": boundary_points,
            "step_boundary_correctness": float(boundary_step / total_area) if step_shape is not None else None,
            "ir_boundary_correctness": float(boundary_ir / total_area),
            "through_hole_checks": hole_checks,
            "screw_recess_checks": recess_checks,
            "patch_boundaries": patch_boundaries,
            "reconstruction_seconds": reconstructed_at - started,
            "stage_seconds": {
                "prepare": prepared_at - started,
                "candidates": candidates_at - prepared_at,
                "boolean_search": reconstructed_at - candidates_at,
                "ir_validation": validated_at - reconstructed_at,
                "scad_export": scad_at - validated_at,
                "step_export_roundtrip": exported_at - scad_at,
                "occupancy_boundary": time.perf_counter() - exported_at,
            },
            "total_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["00023435", "00024448", "00025063", "00140710"])
    parser.add_argument("--output-dir", type=Path, default=Path("example_results/step_validation"))
    parser.add_argument("--resolutions", nargs="+", type=int, default=[24, 48])
    args = parser.parse_args()
    paths = success_paths(Path("csg_process.ipynb"))
    chosen = []
    for model in args.models:
        matches = [path for path in paths if path.parent.name.startswith(model)]
        if len(matches) != 1 or not matches[0].is_file():
            parser.error(f"model {model!r} must identify one available #success input")
        chosen.append(matches[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"backend": f"cadquery-ocp-novtk {version('cadquery-ocp-novtk')}", "models": []}
    for path in chosen:
        try:
            result = validate_model(path, args.output_dir, args.resolutions)
        except Exception as error:
            result = {"model": path.parent.name, "passed": False,
                      "error": f"{type(error).__name__}: {error}"}
        report["models"].append(result)
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(0 if all(result["passed"] for result in report["models"]) else 1)


if __name__ == "__main__":
    main()
