"""Verify the finished D²CSG training batch and its published timings."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
import time

import numpy as np
import trimesh

from experiments.d2csg.run import TIMINGS, archive_summary, timing_averages
from experiments.notebook_baselines.common import write_json


def read_report(path):
    return json.loads(path.read_text())


def check_mesh(output, report):
    path = output / "reconstruction.obj"
    mesh = trimesh.load_mesh(path, merge_norm=True, merge_tex=True)
    if (not len(mesh.faces) or not np.isfinite(mesh.vertices).all()
        or len(mesh.faces) != report["faces"] or len(mesh.vertices) != report["vertices"]
        or bool(mesh.is_volume) != report["is_volume"]
        or bool(mesh.is_watertight) != report["watertight"]):
        raise ValueError(f"mesh readback differs from its report: {path}")


def audit(native, field, manifest, summary):
    field.mkdir(parents=True, exist_ok=True)
    with (native / "results.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {item["id"] for item in manifest}
    if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
        raise ValueError("batch table does not match the frozen manifest")
    fresh = []
    field_items = []
    native_failures = []
    field_failures = []
    retained = []
    native_meshes = field_meshes = 0
    for row in rows:
        ident = row["id"]
        report = read_report(Path(row["report_path"]))
        if report["id"] != ident or report["mode"] != "train":
            raise ValueError(f"wrong fresh-training report: {ident}")
        if row["execution"] == "retained_pilot":
            retained.append(ident)
            if row["testing_seconds"] or row["export_seconds"] or not row["legacy_test_export_seconds"]:
                raise ValueError(f"retained report contains improvised split timings: {ident}")
            check_mesh(Path(row["report_path"]).parent, report)
            native_meshes += 1
            continue

        field_items.append(dict(id=ident, notebook_group=row["notebook_group"]))
        fresh.append(report)
        intervals = [report[key] for key in TIMINGS[:-1] if report.get(key) is not None]
        if not isfinite(report["total_seconds"]) or not all(isfinite(t) and t >= 0 for t in intervals):
            raise ValueError(f"invalid stage timing: {ident}")
        if report["total_seconds"] + 1e-6 < sum(intervals):
            raise ValueError(f"total is shorter than the recorded phases: {ident}")
        if report["status"] in {"ok", "volume_unavailable"}:
            if any(report.get(key) is None for key in TIMINGS[:4]):
                raise ValueError(f"missing training, testing, export or scoring time: {ident}")
            if not Path(report["checkpoint"]).is_file() or not Path(report["checkpoint"]).is_relative_to(Path(report["storage"])):
                raise ValueError(f"fresh checkpoint is missing or outside the case archive: {ident}")
            check_mesh(native / ident, report)
            if not (native / ident / "csg.npz").is_file():
                raise ValueError(f"missing serialized CSG: {ident}")
            native_meshes += 1
        else:
            native_failures.append(ident)

        field_path = field / ident / "report.json"
        if not field_path.is_file():
            field_path.parent.mkdir(exist_ok=True)
            write_json(field_path, dict(id=ident, status="unavailable", mode="field_recheck",
                       native_report_path=row["report_path"],
                       error="Native training/export did not publish a CSG program"))
        field_report = read_report(field_path)
        if field_report["status"] in {"ok", "volume_unavailable"}:
            check_mesh(field / ident, field_report)
            field_meshes += 1
        else:
            field_failures.append(ident)
    if sorted(retained) != ["00023435"] or len(fresh) != summary["batch"]["scheduled_cases"]:
        raise ValueError("the batch has the wrong retained or freshly trained cases")
    for key in TIMINGS:
        values = [case[key] for case in fresh if case.get(key) is not None]
        total = summary["timing_totals"][key]
        if len(values) != total["cases"] or not isclose(sum(values), total["seconds"], abs_tol=1e-9):
            raise ValueError(f"batch timing mismatch: {key}")
    averages = timing_averages(summary["timing_totals"])
    for key, value in averages.items():
        if key in summary and summary[key] != value:
            raise ValueError(f"batch timing average mismatch: {key}")
    archive_summary(field, field_items)
    return dict(status="verified_with_failures" if native_failures or field_failures else "verified",
                retained_cases=retained, scheduled_cases=len(fresh), native_meshes=native_meshes,
                field_meshes=field_meshes, native_failures=native_failures, field_failures=field_failures,
                batch=summary["batch"], timing_totals=summary["timing_totals"], **averages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    summary_path = args.native / "summary.json"
    summary = read_report(summary_path)
    while args.wait and summary["batch"]["status"] == "running":
        time.sleep(20)
        summary = read_report(summary_path)
    if summary["batch"]["status"] != "finished":
        parser.error(f"batch status is {summary['batch']['status']}")
    result = audit(args.native, args.field, read_report(args.manifest)["samples"], summary)
    write_json(args.native / "audit.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
