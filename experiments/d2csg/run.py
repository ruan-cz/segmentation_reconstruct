"""Train or re-export identified notebook shapes and archive actual native outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
from threading import Lock, Thread
import time

import numpy as np
import trimesh

from csg.csg_core.validation import evaluate_mesh_surface, evaluate_mesh_voxels
from experiments.notebook_baselines.common import write_json


ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get("D2CSG_RUN", str(ROOT / ".pytest_cache/d2csg_notebook"))).resolve()
CODE = RUN / "code"
LOCK = Lock()
MANIFEST = RUN / "manifest.json"
TIMINGS = ("training_seconds", "testing_seconds", "export_seconds", "scoring_seconds",
           "field_export_seconds", "field_scoring_seconds", "total_seconds")
FIELDS = ("id", "notebook_group", "status", "mode", "execution", "gpu", *TIMINGS,
          "legacy_test_export_seconds", "watertight", "is_volume", "vertices", "faces", "primitives",
          "positive_components", "negative_components", "voxel_iou_48", "voxel_iou_96",
          "surface_distance_mean", "surface_distance_mean_pct_bbox_diagonal", "shape_normal_consistency",
          "field_status", "field_voxel_iou_96", "report_path", "field_report_path", "error")


def timing_averages(timing_totals):
    """Average each measurement over the cases that recorded it."""
    means = {key: total["seconds"] / total["cases"] if total["cases"] else None
             for key, total in timing_totals.items()}
    return {"mean_case_seconds": means.pop("total_seconds"), "timing_means": means}


def archive_summary(output, manifest, batch=None):
    with LOCK:
        entries = []
        for item in manifest:
            source = Path(item.get("retained_report", output / item["id"] / "report.json"))
            row = {"id": item["id"], "notebook_group": item["notebook_group"], "status": "pending"}
            if source.is_file():
                row.update(json.loads(source.read_text()), report_path=str(source))
                if "retained_report" in item:
                    row["execution"] = "retained_pilot"
                    if "testing_seconds" not in row:
                        row["legacy_test_export_seconds"] = row.pop("export_seconds", None)
            entries.append(row)
        temporary = output / ".results.tmp"
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(entries)
        temporary.replace(output / "results.csv")
        counts = {status: sum(row["status"] == status for row in entries)
                  for status in sorted({row["status"] for row in entries})}
        values = [row["voxel_iou_96"] for row in entries if row.get("voxel_iou_96") is not None]
        timed = [row for row in entries if row.get("execution") != "retained_pilot"
                 and any(row.get(key) is not None for key in TIMINGS)]
        timing = {key: {"seconds": sum(row[key] for row in timed if row.get(key) is not None),
                        "cases": sum(row.get(key) is not None for row in timed)}
                  for key in TIMINGS}
        summary = dict(cases=len(entries), status_counts=counts,
                   meshes=sum("vertices" in row for row in entries),
                   watertight=sum(row.get("watertight") is True for row in entries), scored=len(values),
                   mean_voxel_iou_96=float(np.mean(values)) if values else None,
                   median_voxel_iou_96=float(np.median(values)) if values else None,
                   newly_timed_cases=len(timed), timing_totals=timing, **timing_averages(timing))
        if batch is not None:
            summary["batch"] = {key: val for key, val in batch.items() if key != "clock_start"}
            current_wall = time.monotonic() - batch["clock_start"]
            summary["batch"]["attempt_wall_seconds"] = current_wall
            summary["batch"]["active_wall_seconds"] = batch.get("previous_active_wall_seconds", 0) + current_wall
            if "first_started_utc" in batch:
                end = datetime.fromisoformat(batch["finished_utc"]) if "finished_utc" in batch else datetime.now(timezone.utc)
                summary["batch"]["wall_seconds"] = (end - datetime.fromisoformat(batch["first_started_utc"])).total_seconds()
            else:
                summary["batch"]["wall_seconds"] = current_wall
        write_json(output / "summary.json", summary)


def execute(command, work, timeout, log_path, *, phase_times=None, timing_key=None):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(TMPDIR=str(work), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.monotonic()
    if phase_times is not None and timing_key is None:
        return _test_and_export(command, work, timeout, log_path, env, phase_times)
    try:
        with log_path.open("w", buffering=1) as log:
            print("command:", command, file=log)
            subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout)
    finally:
        elapsed = time.monotonic() - started
        if timing_key is not None:
            phase_times[timing_key] = elapsed
    return elapsed


def _test_and_export(command, work, timeout, log_path, env, report):
    started = time.monotonic()
    export_started = None
    with log_path.open("w", buffering=1) as log:
        print("command:", command, file=log)
        with subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as process:
            def read_log():
                nonlocal export_started
                for line in process.stdout:
                    if export_started is None and line.startswith("csg start time:"):
                        export_started = time.monotonic()
                    log.write(line)

            reader = Thread(target=read_log)
            reader.start()
            try:
                returncode = process.wait(timeout=timeout)
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                finished = time.monotonic()
                reader.join()
                boundary = min(export_started, finished) if export_started is not None else finished
                report["testing_seconds"] = boundary - started
                report["export_seconds"] = finished - boundary if export_started is not None else None
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    if export_started is None:
        raise RuntimeError("phase-3 testing did not reach the native export stage")


def run_case(item, args, manifest, batch, gpu):
    output = args.output / item["id"]
    report_path = output / "report.json"
    if report_path.is_file():
        previous = json.loads(report_path.read_text())
        if previous["mode"] != args.mode:
            raise ValueError(f"{report_path} already exists with mode {previous['mode']!r}")
        return
    started_case = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    work = args.work / item["id"]
    work.mkdir(parents=True, exist_ok=False)
    specs = json.loads((RUN / "specs.json").read_text())
    specs["DataSource"] = str(RUN / "data")
    write_json(work / "specs.json", specs)
    weights = work / "ModelParameters" / item["name"]
    checkpoint = weights / "best_stage3_64.pth"
    ids = ["--start", str(item["index"]), "--end", str(item["index"]+1)]
    common = ["-e", str(work), "-g", str(gpu), "--test", *ids]
    report = dict(item, mode=args.mode, execution="fresh_train" if args.mode == "train" else "checkpoint_reexport",
                  gpu=gpu, status="failed", storage=str(work), training_seconds=None,
                  training_parameters=dict(learning_rate=0.0001, epochs=[500, 500, 500, 1000],
                                           iterations_per_epoch=40, batch_count=2, primitives=1024,
                                           components=64, dropout=3, seed=0) if args.mode=="train" else None,
                  export_parameters=dict(phase=3, sampling_resolution=128, filter_threshold=20, concave_level_set=0.1))
    native = work / "Reconstructions_test_csg" / f'{item["name"]}_stage_3'
    program = native / "csg.npz"
    stage = "checkpoint"
    try:
        if args.mode == "cache":
            weights.mkdir(parents=True)
            checkpoint.symlink_to(Path(item["checkpoint"]))
        else:
            stage = "training"
            execute(
                [str(args.python), "-Bu", str(CODE / "fine-tuning_dropout.py"), *common],
                work, args.train_timeout, output / "training.log",
                phase_times=report, timing_key="training_seconds")
            if not all((weights / f"best_stage{phase}_64.pth").is_file() for phase in range(4)):
                raise RuntimeError("training did not produce the four phase checkpoints")
        report["checkpoint"] = str(checkpoint.resolve())
        report["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
        stage = "test"
        try:
            execute(
                [str(args.python), "-Bu", str(CODE / "test.py"), *common, "-p", "3", "-c", checkpoint.stem, "--csg"],
                work, args.export_timeout, output / "export.log", phase_times=report)
        finally:
            if report.get("export_seconds") is not None:
                stage = "export"
            if program.is_file():
                archive_artifact(program, output / "csg.npz", args.artifacts, item["id"])
        mesh_path = native.with_suffix(".obj")
        if not program.is_file() or not mesh_path.is_file():
            raise RuntimeError("native export did not produce both CSG program and OBJ")
        stage = "readback"
        exported = trimesh.load_mesh(mesh_path, merge_norm=True, merge_tex=True)
        if not len(exported.faces) or not np.isfinite(exported.vertices).all():
            raise ValueError("native CSG OBJ is empty or nonfinite")
        exported.vertices = exported.vertices * item["scale"] + np.asarray(item["center"])
        mesh_output = output / "reconstruction.obj"
        serialized = work / "reconstruction_source.obj"
        serialized.write_text(trimesh.exchange.obj.export_obj(exported, digits=17))
        archive_artifact(serialized, mesh_output, args.artifacts, item["id"])
        prediction = trimesh.load_mesh(output / "reconstruction.obj", merge_norm=True, merge_tex=True)
        with np.load(output / "csg.npz") as model:
            left, right = model["left_ops"], model["right_ops"]
            mask = ~model["unused_convex"].astype(bool)
            assert len(mask) == left.shape[1] + right.shape[1]
            assert model["quadrics"].shape == (7, left.shape[0] + right.shape[0])
            used_left, used_right = mask[:left.shape[1]], mask[left.shape[1]:]
            report.update(primitives=int(np.any(left[:, used_left] > 0, axis=1).sum()
                                         + np.any(right[:, used_right] > 0, axis=1).sum()),
                          positive_components=int(used_left.sum()), negative_components=int(used_right.sum()))
        report.update(watertight=bool(prediction.is_watertight), is_volume=bool(prediction.is_volume),
                      vertices=len(prediction.vertices), faces=len(prediction.faces))
        stage = "scoring"
        started = time.monotonic()
        reference = trimesh.load_mesh(item["source"], merge_norm=True, merge_tex=True)
        surface = evaluate_mesh_surface(prediction, reference)
        report.update(surface_metrics=surface, surface_distance_mean=surface["surface_distance_mean"],
                      surface_distance_mean_pct_bbox_diagonal=100*surface["surface_distance_mean"]/item["scale"],
                      shape_normal_consistency=surface["normal_consistency"],
                      status="ok" if prediction.is_volume and reference.is_volume else "volume_unavailable")
        if report["status"] == "ok":
            for resolution in (48, 96):
                metrics = evaluate_mesh_voxels(prediction, reference, resolution)
                report[f"metrics_{resolution}"] = metrics
                report[f"voxel_iou_{resolution}"] = metrics["voxel_iou"]
        report["scoring_seconds"] = time.monotonic()-started
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError, ImportError, AssertionError) as error:
        report.update(stage=stage, error=f"{type(error).__name__}: {error}",
                      status="timeout" if isinstance(error, subprocess.TimeoutExpired) else "failed")
    if args.field_output is not None and (output / "csg.npz").is_file():
        from experiments.d2csg import recheck

        field_args = argparse.Namespace(native=args.output, output=args.field_output, python=args.python,
                                        resolution=192, scratch=args.scratch, artifacts=args.field_artifacts)
        # The field scorer reads the native report to inherit its checkpoint provenance.
        write_json(report_path, report)
        recheck.run_case(item, field_args, [case for case in manifest if "retained_report" not in case])
        field_path = args.field_output / item["id"] / "report.json"
        field = json.loads(field_path.read_text())
        report.update(field_status=field["status"], field_report_path=str(field_path),
                      field_voxel_iou_96=field.get("voxel_iou_96"),
                      field_export_seconds=field.get("export_seconds"),
                      field_scoring_seconds=field.get("scoring_seconds"))
    report["total_seconds"] = time.monotonic() - started_case
    write_json(report_path, report)
    archive_summary(args.output, manifest, batch)
    print(item["id"], report["status"], report.get("voxel_iou_96"), report.get("error", ""), flush=True)


def archive_artifact(source, destination, storage, ident):
    if storage is None:
        shutil.copyfile(source, destination)
        return
    target = storage / ident / destination.name
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    destination.symlink_to(os.path.relpath(target, destination.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--gpu", type=int, action="append", required=True)
    parser.add_argument("--mode", choices=("cache","train"), required=True)
    parser.add_argument("--sample", action="append")
    parser.add_argument("--retain-report", type=Path, action="append", default=[])
    parser.add_argument("--prior-summary", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--export-timeout", type=int, default=1200)
    parser.add_argument("--train-timeout", type=int, default=7200)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--field-output", type=Path)
    parser.add_argument("--field-artifacts", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.work = args.work.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())["samples"]
    if args.workers < 1 or len(args.gpu) != len(set(args.gpu)):
        parser.error("use at least one worker and specify each GPU once")
    if args.field_output is not None and args.scratch is None:
        parser.error("--field-output requires --scratch")
    for key in ("artifacts", "field_output", "field_artifacts", "scratch"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.resolve())
            getattr(args, key).mkdir(parents=True, exist_ok=True)
    retained = {}
    for path in args.retain_report:
        report = json.loads(path.read_text())
        ident = report["id"]
        if ident in retained or ident not in {item["id"] for item in manifest} or report["mode"] != args.mode:
            parser.error(f"invalid retained report {path}")
        retained[ident] = str(path.resolve())
    selected = [item for item in manifest if not args.sample or item["id"] in args.sample]
    if args.sample and len(selected) != len(set(args.sample)):
        parser.error("unknown case in --sample")
    indexed = [{**item, "retained_report": retained[item["id"]]} if item["id"] in retained else item
               for item in manifest if item in selected or item["id"] in retained]
    queued = [item for item in selected if item["id"] not in retained]
    workers = Queue()
    for gpu in args.gpu:
        for _ in range(args.workers):
            workers.put(gpu)

    def run_on_gpu(item):
        gpu = workers.get()
        try:
            run_case(item, args, indexed, batch, gpu)
        finally:
            workers.put(gpu)

    batch = dict(status="running", pid=os.getpid(), scheduled_cases=len(queued), retained_cases=len(retained),
                 gpus=args.gpu, workers_per_gpu=args.workers,
                 started_utc=datetime.now(timezone.utc).isoformat(), clock_start=time.monotonic())
    if args.prior_summary is not None:
        prior = json.loads(args.prior_summary.read_text())["batch"]
        if prior["status"] != "interrupted" or prior["scheduled_cases"] != len(queued):
            parser.error("--prior-summary must identify the interrupted attempt for these cases")
        batch.update(first_started_utc=prior.get("first_started_utc", prior["started_utc"]),
                     previous_active_wall_seconds=prior.get("active_wall_seconds", prior["wall_seconds"]),
                     prior_summary=str(args.prior_summary.resolve()))
    archive_summary(args.output, indexed, batch)
    try:
        with ThreadPoolExecutor(max_workers=args.workers * len(args.gpu)) as pool:
            list(pool.map(run_on_gpu, queued))
    except BaseException:
        batch["status"] = "interrupted"
        raise
    else:
        batch["status"] = "finished"
    finally:
        batch["finished_utc"] = datetime.now(timezone.utc).isoformat()
        archive_summary(args.output, indexed, batch)


if __name__ == "__main__":
    main()
