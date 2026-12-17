"""Run and summarize the full CADFit geometry-only experiment."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
from statistics import mean, median, quantiles
import subprocess
import sys
from time import monotonic, sleep


ROOT = Path(__file__).resolve().parents[2]
COHORTS = {
    "notebook": (ROOT / "experiments/point2cyl/test/manifest.json", 5, 12, 3600, None),
    "abc": (ROOT / "experiments/abc0000_reconstruction/manifest.json", 32, 1, 240, 120),
}
TIMES = ("seconds", "reconstruction_seconds", "cadfit_wall_seconds", "cadfit_seconds", "scoring_seconds")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0}
    return dict(n=len(values), total=sum(values), mean=mean(values), median=median(values),
                p95=quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
                minimum=min(values), maximum=max(values))


def collect(raw, name, items, reuse_id, final, abc_scored_ids):
    rows = []
    for item in items:
        model_id = item["id"]
        directory = raw / name / model_id
        path = directory / "report.json"
        if not path.is_file():
            continue
        report = read_json(path)
        timing_path = directory / "timing.json"
        timing = read_json(timing_path) if timing_path.is_file() else {}
        recorded = dict(timing, **report)
        voxels = report.get("voxel_metrics", {})
        fixed = report.get("fixed_voxel_metrics", {})
        row = dict(id=model_id, group=item.get("notebook_group", item.get("document")),
                   status=report["status"], reused=name == "notebook" and model_id == reuse_id,
                   score_status=report.get("score_status", "ok" if voxels else None),
                   watertight=report.get("watertight"), solids=report.get("solids"),
                   cadfit_iou=report.get("cadfit_iou"),
                   voxel_iou_48=voxels.get("48", {}).get("voxel_iou"),
                   voxel_iou_96=voxels.get("96", {}).get("voxel_iou"),
                   grid_resolution=report.get("grid_resolution"),
                   fixed_iou=fixed.get("voxel_iou"), missing_volume_ratio=fixed.get("missing_volume_ratio"),
                   extra_volume_ratio=fixed.get("extra_volume_ratio"),
                   boundary_accuracy=fixed.get("boundary_accuracy"),
                   error=report.get("error", report.get("score_error")))
        row.update({key: recorded.get(key) for key in TIMES})
        if recorded.get("recovered_native"):
            # The wrapper only measured export and scoring after recovery.
            row["seconds"] = None
        rows.append(row)
    status_counts = dict(Counter(row["status"] for row in rows))
    summary = dict(expected=len(items), reported=len(rows), status_counts=status_counts,
                   score_counts=dict(Counter(row["score_status"] or "unavailable" for row in rows)),
                   watertight=sum(row["watertight"] is True for row in rows),
                   reused=sum(row["reused"] for row in rows))
    if final and rows:
        timings = [row for row in rows if not row["reused"]]
        summary["timing_seconds"] = {
            status: {key: stats(row[key] for row in timings if status == "all" or row["status"] == status)
                     for key in TIMES}
            for status in ("all", *sorted({row["status"] for row in timings}))
        }
        summary["iou"] = {key: stats(row[key] for row in rows)
                          for key in ("cadfit_iou", "voxel_iou_48", "voxel_iou_96", "fixed_iou")}
        if name == "abc" and len(rows) == len(items):
            summary["fixed_iou_failed_as_zero_all_cases"] = mean(row["fixed_iou"] or 0 for row in rows)
            comparable = [row for row in rows if row["id"] in abc_scored_ids]
            summary["fixed_iou_failed_as_zero_previous_fixed_domain"] = dict(
                n=len(comparable), mean=mean(row["fixed_iou"] or 0 for row in comparable))
        table = raw / f"{name}.csv"
        with table.with_suffix(".tmp").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        table.with_suffix(".tmp").replace(table)
    return summary


def run(args, raw):
    available = iter(sorted(os.sched_getaffinity(0)))
    required = sum(workers * inner for _, workers, inner, _, _ in COHORTS.values())
    if len(os.sched_getaffinity(0)) < required:
        raise ValueError(f"This batch requires {required} available logical CPUs")
    record_path = raw / "run.json"
    if record_path.exists():
        raise FileExistsError(f"Existing batch: {record_path}")
    project = args.project.resolve()
    upstream = subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip()
    upstream_diff = subprocess.check_output(["git", "-C", str(project), "status", "--short",
                                            "--untracked-files=no"], text=True).strip()
    stored = args.reuse.resolve()
    previous = read_json(stored / "report.json")
    if previous["status"] != "ok" or not (stored / "reconstruction.step").is_file():
        raise ValueError(f"Invalid prior reconstruction: {stored}")
    prior = read_json(ROOT / "experiments/cadfit/deployment.json")
    if prior["commit"] != upstream or upstream_diff:
        raise ValueError("CADFit checkout differs from the verified prior run")
    (raw / "notebook").mkdir()
    (raw / "notebook" / previous["id"]).symlink_to(stored, target_is_directory=True)
    (raw / "logs").mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MPLCONFIGDIR=str(raw / "mpl"))
    items = {name: read_json(config[0])["samples"] for name, config in COHORTS.items()}
    previous_scores = ROOT / "experiments/abc0000_reconstruction/fixed.csv"
    with previous_scores.open(newline="") as handle:
        abc_scored_ids = {row["id"] for row in csv.DictReader(handle) if row["scores_status"] == "ok"}
    groups = {}
    jobs = []
    for name, (manifest, workers, inner, timeout, reconstruction_timeout) in COHORTS.items():
        groups[name] = dict(manifest=str(manifest), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                            workers=workers, inner_workers=inner, timeout=timeout,
                            reconstruction_timeout=reconstruction_timeout, commands=[])
        for worker in range(workers):
            cpus = ",".join(str(next(available)) for _ in range(inner))
            argv = ["taskset", "-c", cpus, sys.executable, "-Bu", "-m", "experiments.notebook_baselines.cadfit",
                    "--project", str(project), "--output", str(raw / name), "--dataset", name,
                    "--manifest", str(manifest), "--workers", str(workers), "--worker", str(worker),
                    "--inner-workers", str(inner), "--timeout", str(timeout)]
            if reconstruction_timeout:
                argv += ["--reconstruction-timeout", str(reconstruction_timeout)]
            groups[name]["commands"].append(argv)
            jobs.append((name, worker, argv))
    write_json(record_path, dict(started_at=timestamp(), upstream_commit=upstream,
               upstream_tracked_changes=upstream_diff, cohorts=groups, reuse=str(stored),
               seed=0, max_iterations=1, sketch_filter=False, fillet_chamfer=False,
               abc_grid="Reference AABB + 25% per side; 48^3, then 96^3 if reference occupancy is empty",
               abc_previous_score_table=str(previous_scores),
               abc_previous_score_table_sha256=hashlib.sha256(previous_scores.read_bytes()).hexdigest(),
               abc_failed_as_zero_eligible_count=len(abc_scored_ids),
               thread_limits={key: env[key] for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
               adapters={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__).resolve(), ROOT / "experiments/notebook_baselines/cadfit.py",
                                      ROOT / "experiments/notebook_baselines/common.py")}))
    processes = {name: [] for name in COHORTS}
    started = monotonic()
    finished = {}

    def snapshot(final=False):
        cohorts = {}
        for name in COHORTS:
            cohort = collect(raw, name, items[name], previous["id"], final, abc_scored_ids)
            cohort["wall_seconds"] = finished.get(name, monotonic() - started)
            cohort["worker_errors"] = sum(proc.poll() not in (None, 0) for proc in processes[name])
            cohorts[name] = cohort
        data = dict(finished=final, updated_at=timestamp(), wall_seconds=monotonic() - started, cohorts=cohorts)
        write_json(raw / ("summary.json" if final else "progress.json"), data)
        return all(c["reported"] == c["expected"] and not c["worker_errors"] for c in cohorts.values())

    def cancel(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        for name, worker, argv in jobs:
            with (raw / "logs" / f"{name}-{worker:02d}.log").open("w") as log:
                processes[name].append(subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=log))
        last_snapshot = 0
        while len(finished) < len(COHORTS):
            now = monotonic()
            for name, workers in processes.items():
                if name not in finished and all(proc.poll() is not None for proc in workers):
                    finished[name] = now - started
            if now - last_snapshot >= 60:
                snapshot()
                last_snapshot = now
            if len(finished) < len(COHORTS):
                sleep(2)
    except BaseException:
        for workers in processes.values():
            for proc in workers:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
        raise
    return 0 if snapshot(final=True) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, required=True)
    args = parser.parse_args()
    raw = args.raw.resolve()
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args, raw)


if __name__ == "__main__":
    sys.exit(main())
