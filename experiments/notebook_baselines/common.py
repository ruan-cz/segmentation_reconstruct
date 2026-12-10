"""Record per-case reconstruction output for the Notebook baseline runs."""

import argparse
import contextlib
import inspect
import json
from pathlib import Path
import signal
from time import perf_counter
import traceback

import numpy as np
import trimesh


MANIFEST = Path(__file__).resolve().parents[1] / "point2cyl/test/manifest.json"
HAS_SURFACE_SEED = "seed" in inspect.signature(trimesh.sample.sample_surface).parameters


def parser():
    result = argparse.ArgumentParser()
    result.add_argument("--output", required=True, type=Path)
    result.add_argument("--sample", action="append")
    result.add_argument("--workers", type=int, default=1)
    result.add_argument("--worker", type=int, default=0)
    result.add_argument("--timeout", type=int, default=240)
    return result


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_cases(args, predict, manifest=MANIFEST):
    cases = json.loads(manifest.read_text())["samples"]
    if args.sample:
        cases = [case for case in cases if case["id"] in args.sample]
        if len(cases) != len(set(args.sample)):
            raise ValueError("Unknown sample ID")
    cases = cases[args.worker::args.workers]
    args.output.mkdir(parents=True, exist_ok=True)

    def timeout(_signal, _frame):
        raise TimeoutError("Per-case time limit reached")

    signal.signal(signal.SIGALRM, timeout)
    for case in cases:
        output = args.output / case["id"]
        output.mkdir(exist_ok=True)
        report_path = output / "report.json"
        if report_path.exists():
            continue
        start = perf_counter()
        signal.alarm(args.timeout)
        try:
            with (output / "run.log").open("w") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    details = predict(Path(case["source"]), output)
                    mesh_path = output / "reconstruction.obj"
                    mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
                    if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
                        raise ValueError("Reconstruction mesh is empty or nonfinite")
            report = dict(status="ok", vertices=len(mesh.vertices), faces=len(mesh.faces),
                          watertight=bool(mesh.is_watertight), **details)
            (output / "run.log").unlink()
        except Exception as error:
            report = dict(status="timeout" if isinstance(error, TimeoutError) else "failed",
                          error=f"{type(error).__name__}: {error}",
                          traceback=traceback.format_exc())
        finally:
            signal.alarm(0)
        write_json(report_path, dict(case, seconds=perf_counter() - start, **report))
        print(case["id"], report["status"], report.get("error", ""), flush=True)


def sample_points(source, count, seed=0):
    mesh = trimesh.load(str(source), force="mesh", process=False)
    if HAS_SURFACE_SEED:
        points, faces = trimesh.sample.sample_surface(mesh, count, seed=seed)
    else:
        np.random.seed(seed)
        points, faces = trimesh.sample.sample_surface(mesh, count)
    return mesh, points, faces
