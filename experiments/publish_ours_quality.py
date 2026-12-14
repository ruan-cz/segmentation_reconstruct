"""Publish verified Ours Notebook reports and update the active quality index."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


SUMMARY_NAME = "ours_notebook_quality_report.csv"
MODES = ("quality", "compact")
METADATA = ("report_path", "score_protocol", "sketch_expression", "sketch_status", "simplified_profiles")
SCAD_IOU_FIELDS = {
    "scad_voxel_iou_96": "after_scad_96",
    "scad_vs_obj_iou_96": "after_obj_vs_scad_96",
}
SKETCH_IOU_FIELDS = {"sketch_obj_iou_48": "obj_48", "sketch_obj_iou_96": "obj_96",
                     "sketch_scad_iou_48": "scad_48"}


def _iou(metrics):
    value = float(metrics["voxel_iou"])
    if not 0 <= value <= 1:
        raise ValueError(f"invalid voxel IoU: {value}")
    return value


def _scad_fields(report):
    scores = report.get("scad_scores", report.get("scores", {}))
    return {
        "scad_watertight": report.get("after_scad", {}).get("watertight"),
        **{column: _iou(scores[key]) if key in scores else None
           for column, key in SCAD_IOU_FIELDS.items()},
    }


def _quality_fields(report, mode):
    if "scores" in report:
        scores = report["scores"]
        after = report["after"]
        step = after.get("step")
        before_obj = _iou(scores["before_obj_96"])
        current_obj = _iou(scores["after_obj_96"])
        archived_obj = _iou(scores["archive_obj_96"])
        sketch = report.get("sketch_expression", {})
        loss_budget = float(sketch.get("max_iou_loss", 0)) if mode == "compact" else 0.0
        if not 0 <= loss_budget < 1:
            raise ValueError("invalid compact sketch loss budget")
        if current_obj < max(before_obj, archived_obj) - loss_budget - 1e-9:
            raise ValueError("published OBJ would regress on the shared grid")
        return {
            "provenance": report.get("provenance", "fresh_auto_component_csg_paired"),
            "status": "ok",
            "watertight": after["obj_watertight"],
            "step": bool(step),
            "step_solids": step["solids"] if step else None,
            "baseline_ir_iou_96": _iou(scores["before_ir_96"]),
            "ir_voxel_iou_96": _iou(scores["after_ir_96"]),
            "baseline_obj_iou_96": before_obj,
            "voxel_iou_96": current_obj,
            "surface_distance_mean_pct_bbox_diagonal": after["surface_distance_pct"],
            "reconstruction_wall_seconds": report.get("reconstruction_wall_seconds"),
            "component_refinement": report["refinement"]["status"],
            "score_protocol": report["score_protocol"],
        }
    return {
        "provenance": report["provenance"],
        "status": report["status"],
        "watertight": report["obj_watertight"],
        "step": report["step"],
        "step_solids": report.get("step_solids"),
        "baseline_ir_iou_96": _iou(report["baseline_ir_metrics"]),
        "ir_voxel_iou_96": _iou(report["ir_metrics"]),
        "baseline_obj_iou_96": _iou(report["baseline_obj_metrics"]),
        "voxel_iou_96": _iou(report["obj_metrics"]),
        "surface_distance_mean_pct_bbox_diagonal": report["surface_distance_mean_pct"],
        "reconstruction_wall_seconds": report.get("reconstruction_wall_seconds"),
        "component_refinement": report["component_refinement"]["status"],
        "score_protocol": report["score_protocol"],
    }


def _repo_relative(root, path):
    path = Path(os.path.abspath(root / path))
    return path.relative_to(root)


def publish_quality(root, reports, *, mode="quality", comparison=None, scad_only=False):
    """Index already-verified artifacts as a single atomic CSV update."""
    root = Path(root).resolve()
    if mode not in MODES:
        raise ValueError(f"unknown Ours sketch mode: {mode}")
    summary = root / "experiments" / f"our_auto_{mode}" / SUMMARY_NAME
    directory = os.open(summary.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        return _publish_locked(root, summary, reports, mode, comparison, scad_only)
    finally:
        os.close(directory)


def _publish_locked(root, summary, reports, mode, comparison, scad_only):
    cases = summary.parent.relative_to(root) / "test"
    with summary.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = list(dict.fromkeys([*reader.fieldnames, *METADATA, "scad_watertight",
                                      *SCAD_IOU_FIELDS, *SKETCH_IOU_FIELDS]))
        rows = {row["id"]: row for row in reader}
    for ident, row in rows.items():
        row.setdefault("report_path", str(cases / ident / "report.json"))
        row.setdefault("score_protocol", "archive_20261208")
        row.setdefault("sketch_expression", mode)
        if "latest_comparison_path" in columns:
            row.setdefault("latest_comparison_path", "")

    updated = set()
    for report_path in reports:
        path = _repo_relative(root, report_path)
        report = json.loads((root / path).read_text(encoding="utf-8"))
        ident = report["id"]
        case = cases / ident
        if ident not in rows or path.name != "report.json" or case not in path.parents or ident in updated:
            raise ValueError(f"invalid or duplicate model report: {path}")
        row = rows[ident]
        scad = _scad_fields(report)
        sketch = report.get("sketch_expression", {})
        if sketch.get("mode", mode) != mode:
            raise ValueError(f"{path}: mode does not match its publication directory")
        sketch_fields = {"sketch_expression": mode, "sketch_status": sketch.get("status"),
                         "simplified_profiles": sketch.get("simplified_profiles")}
        scores = report.get("sketch_test_scores", {})
        sketch_fields.update({column: _iou(scores[key]) if key in scores else None
                              for column, key in SKETCH_IOU_FIELDS.items()})
        if scad_only:
            artifact = root / path.parent / "csg.scad"
            if (row["report_path"] != path.as_posix() or not artifact.is_file()
                    or artifact.stat().st_size == 0 or scad["scad_watertight"] is not True
                    or any(scad[column] is None for column in SCAD_IOU_FIELDS)):
                raise ValueError(f"{path}: expected a verified SCAD update to the active report")
            row.update(scad, **sketch_fields)
            updated.add(ident)
            continue
        fields = {**_quality_fields(report, mode), **scad, **sketch_fields}
        if fields["status"] != "ok" or fields["watertight"] is not True:
            raise ValueError(f"{path}: expected a verified watertight result")
        if row["step"] == "True" and fields["step"] is not True:
            raise ValueError(f"{path}: expected a valid STEP to preserve the published result")
        if (
            "scores" in report
            and row["report_path"] != path.as_posix()
            and row["report_path"] != report.get("comparison_baseline_report_path")
        ):
            raise ValueError(f"{path}: paired comparison does not use the current published report")
        required = ["csg.json", "csg.scad", "reconstruction.obj"]
        if fields["step"]:
            if type(fields["step_solids"]) is not int or fields["step_solids"] < 1:
                raise ValueError(f"{path}: missing STEP solid count")
            required.append("reconstruction.step")
        for name in required:
            artifact = root / path.parent / name
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise ValueError(f"missing published artifact: {artifact}")
        row.update(fields, report_path=path.as_posix())
        updated.add(ident)

    if comparison is not None:
        path = _repo_relative(root, comparison)
        with (root / path).open(newline="", encoding="utf-8") as stream:
            ids = [record["id"] for record in csv.DictReader(stream)]
        if not ids or not set(ids) <= rows.keys() or len(ids) != len(set(ids)) or not updated <= set(ids):
            raise ValueError(f"comparison has missing, duplicate or unknown models: {path}")
        if "latest_comparison_path" not in columns:
            columns.append("latest_comparison_path")
        for ident in ids:
            rows[ident]["latest_comparison_path"] = path.as_posix()

    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=summary.parent, prefix=".quality-", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
            stream.flush()
            temporary.chmod(summary.stat().st_mode & 0o777)
            temporary.replace(summary)
        finally:
            temporary.unlink(missing_ok=True)
    return len(updated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path, help="verified model report.json files")
    parser.add_argument("--mode", choices=MODES, default="quality", help="model result directory and quality index")
    parser.add_argument("--comparison", type=Path, help="batch comparison CSV for the evaluated models")
    parser.add_argument("--scad-only", action="store_true", help="update SCAD metrics on existing published rows")
    args = parser.parse_args()
    if not args.reports and args.comparison is None:
        parser.error("specify model reports or a batch comparison")
    if args.scad_only and (not args.reports or args.comparison is not None):
        parser.error("SCAD-only publication takes active model reports without a batch comparison")
    root = Path(__file__).resolve().parents[1]
    count = publish_quality(root, [path.absolute() for path in args.reports],
                            mode=args.mode,
                            comparison=args.comparison.absolute() if args.comparison else None,
                            scad_only=args.scad_only)
    print(f"Updated {count} published model reports in experiments/our_auto_{args.mode}/{SUMMARY_NAME}")


if __name__ == "__main__":
    main()
