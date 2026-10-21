"""Run the notebook's complete #success set, saving per-model exports and metrics."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import json
import hashlib
from pathlib import Path
import platform
import time
import traceback

from .verify_step_success import success_paths, validate_model, check_openscad_preview


def quality_issues(result):
    issues = []
    if result.get("openscad_preview", {}).get("passed") is False:
        issues.append("OpenSCAD preview failed")
    if not result.get("passed"):
        issues.append(result.get("step_error") or result.get("error") or "export/roundtrip checks failed")
    validation = result.get("reconstruction_validation", {})
    if validation.get("voxel_iou") is not None and validation["voxel_iou"] < 0.98:
        issues.append(f"IR/mesh IoU={validation['voxel_iou']:.6f} < 0.98")
    for kind in ("ir", "step"):
        value = result.get(f"{kind}_boundary_correctness")
        if value is not None and value < 0.98:
            issues.append(f"{kind} boundary={value:.6f} < 0.98")
    for grid in result.get("voxel_checks", []):
        if grid["ir_mesh_iou"] < 0.98:
            issues.append(f"IR/mesh IoU@{grid['resolution']}={grid['ir_mesh_iou']:.6f} < 0.98")
    return issues


def save_summary(root, all_paths, records):
    ordered = [records[path.parent.name] for path in all_paths if path.parent.name in records]
    report = {
        "updated_local": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "backend": f"cadquery-ocp-novtk {version('cadquery-ocp-novtk')}",
        "python": platform.python_version(), "platform": platform.platform(), "time_unit": "seconds",
        "expected_models": len(all_paths), "completed_models": len(ordered),
        "acceptance": {"ir_mesh_iou_min": 0.98, "boundary_min": 0.98,
                       "step_ir_iou_min": 0.995, "roundtrip_volume_relative_max": 1e-6,
                       "volume_fallback": "converged triangulation; absolute difference <= max(1e-6*volume,4*tolerance*area)",
                       "coverage_note": "patch association coverage is reported, not a geometric pass criterion"},
        "models": ordered,
    }
    (root / "success_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    fields = ["model", "passed", "scad_exists", "step_exists", "step_valid", "surface_coverage",
              "mean_fitting_error", "ir_mesh_iou", "missing_volume_ratio", "extra_volume_ratio",
              "step_ir_iou_24", "step_ir_iou_48", "step_mesh_iou_48", "ir_boundary", "step_boundary",
              "reconstruction_seconds", "scad_seconds", "step_seconds", "total_seconds", "issues"]
    with (root / "success_report.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in ordered:
            validation = result.get("reconstruction_validation", {})
            grids = {grid["resolution"]: grid for grid in result.get("voxel_checks", [])}
            timings = result.get("stage_seconds", {})
            writer.writerow({
                "model": result["model"], "passed": result.get("batch_passed", False),
                "scad_exists": Path(result.get("scad", "missing.scad")).is_file(),
                "step_exists": Path(result.get("step", "missing.step")).is_file(),
                "step_valid": (result.get("roundtrip") or {}).get("valid", False),
                "surface_coverage": validation.get("surface_coverage"),
                "mean_fitting_error": validation.get("mean_fitting_error"),
                "ir_mesh_iou": validation.get("voxel_iou"),
                "missing_volume_ratio": validation.get("missing_volume_ratio"),
                "extra_volume_ratio": validation.get("extra_volume_ratio"),
                "step_ir_iou_24": grids.get(24, {}).get("step_ir_iou"),
                "step_ir_iou_48": grids.get(48, {}).get("step_ir_iou"),
                "step_mesh_iou_48": grids.get(48, {}).get("step_mesh_iou"),
                "ir_boundary": result.get("ir_boundary_correctness"),
                "step_boundary": result.get("step_boundary_correctness"),
                "reconstruction_seconds": result.get("reconstruction_seconds"),
                "scad_seconds": timings.get("scad_export"),
                "step_seconds": timings.get("step_export_roundtrip"),
                "total_seconds": result.get("total_seconds"),
                "issues": "; ".join(result.get("quality_issues", [])),
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="model prefixes; omitted means all #success models")
    parser.add_argument("--output-dir", type=Path, default=Path("example_results"))
    parser.add_argument("--resolutions", nargs="+", type=int, default=[24, 48])
    parser.add_argument("--resume", action="store_true", help="skip existing model reports")
    parser.add_argument("--openscad", type=Path, help="optional OpenSCAD CLI executable for actual previews")
    args = parser.parse_args()
    paths = success_paths(Path("csg_process.ipynb"))
    if len(paths) != 20 or len({path.parent.name for path in paths}) != 20:
        parser.error("expected exactly 20 distinct #success inputs")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error(f"missing input files: {missing}")
    chosen = paths
    if args.models:
        chosen = []
        for prefix in args.models:
            matches = [path for path in paths if path.parent.name.startswith(prefix)]
            if len(matches) != 1:
                parser.error(f"ambiguous/unknown model prefix: {prefix}")
            chosen.extend(matches)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for path in paths:
        report_path = args.output_dir / path.parent.name / "csg_report.json"
        if report_path.is_file():
            records[path.parent.name] = json.loads(report_path.read_text(encoding="utf8"))
    for index, path in enumerate(chosen, 1):
        name = path.parent.name
        if args.resume and name in records:
            continue
        output = args.output_dir / name
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        print(f"[{index}/{len(chosen)}] {name}", flush=True)
        try:
            result = validate_model(path, output, args.resolutions)
            if args.openscad:
                result["openscad_preview"] = check_openscad_preview(args.openscad, Path(result["scad"]))
        except Exception as error:
            result = {"model": name, "input": path.as_posix(), "passed": False,
                      "error": f"{type(error).__name__}: {error}",
                      "traceback": traceback.format_exc(), "total_seconds": time.perf_counter() - started}
        result["quality_issues"] = quality_issues(result)
        result["batch_passed"] = not result["quality_issues"]
        result["source_sha256"] = {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ("csg/csg_core/candidates.py", "csg/csg_core/boolean.py", "csg/csg_core/step.py",
                         "csg/csg_core/openscad.py", "csg/graph_construct.py",
                         "primitive_fitting/geometry_primitive.py",
                         "csg/test/verify_step_success.py", "csg/test/batch_success.py")
        }
        result["output_files"] = {}
        for kind in ("scad", "step"):
            file = output / f"{name}.{kind}"
            result["output_files"][kind] = {
                "path": file.as_posix(), "exists": file.is_file(),
                "bytes": file.stat().st_size if file.is_file() else None,
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None,
                "generated_this_run": bool(result.get(kind) and (kind == "scad" or not result.get("step_error"))),
            }
        (output / "csg_report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        records[name] = result
        save_summary(args.output_dir, paths, records)
        print(f"RESULT {name[:8]} pass={result['batch_passed']} seconds={result['total_seconds']:.2f} "
              f"issues={result['quality_issues']}", flush=True)
    raise SystemExit(0 if len(records) == 20 and all(r.get("batch_passed") for r in records.values()) else 1)


if __name__ == "__main__":
    main()
