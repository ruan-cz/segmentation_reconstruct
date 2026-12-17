"""Run CADFit on the Notebook or ABC mesh cohort."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import cadquery as cq
import numpy as np
import trimesh

from csg.csg_core.validation import (
    _mesh_contains_grid, _occupancy_metrics, evaluate_mesh_surface, evaluate_mesh_voxels,
)
from ..abc0000_reconstruction.benchmark import (
    BOUNDARY_OFFSET, BOUNDARY_SAMPLES, FIXED_BOX_PADDING, VOXEL_RESOLUTION,
)
from .common import MANIFEST, parser, run_cases, write_json


def run_cadfit(project, input_dir, output_dir, env, model_id, learned=False):
    # The upstream contour extractor uses a fixed filename in its working directory.
    with TemporaryDirectory(prefix=f"cadfit-{model_id}-") as work_dir:
        scratch = Path(work_dir) / "output"
        if learned:
            (output_dir.parent / "scratch_path.txt").write_text(str(scratch))
        command = [sys.executable, "-Bu", str(project / "run_pipeline.py"),
                   str(input_dir), "--output-folder", str(scratch), "--max-iterations", "1"]
        if learned:
            command.append("--filter-sketches")
            env = dict(env, CADFIT_FILTER_LOG=str(output_dir.parent / "filter.log"))
        with subprocess.Popen(command, cwd=work_dir, env=env, stdout=sys.stdout,
                              stderr=sys.stderr, start_new_session=True) as pipeline:
            try:
                status = pipeline.wait()
            except BaseException:
                # The per-case alarm must also stop CADFit's worker processes.
                try:
                    os.killpg(pipeline.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
        if learned and not (Path(env["CADFIT_FILTER_LOG"]).is_file() and
                            "FILTER_COMPLETED" in Path(env["CADFIT_FILTER_LOG"]).read_text()):
            raise RuntimeError("No confirmed CADFit classifier pass. See filter.log and run.log")
        case = scratch / model_id
        report = case / "final_iou.json"
        if status or not report.is_file():
            raise RuntimeError(f"CADFit did not finish reconstruction (exit {status}); see run.log")
        target = output_dir / model_id
        target.mkdir(parents=True, exist_ok=True)
        for path in case.iterdir():
            if path.stem == "best_greedy_parallel_iterative" or path.name.endswith("_alphawrap.stl"):
                shutil.copyfile(path, target / path.name)
        native = json.loads(report.read_text())
        native["reconstruction"] = str(target / "best_greedy_parallel_iterative.stl")
        write_json(target / report.name, native)
        return native


@contextmanager
def reconstruction_budget(seconds):
    if seconds is None:
        yield
        return
    remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    started = perf_counter()
    signal.setitimer(signal.ITIMER_REAL, min(remaining, seconds) if remaining else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, remaining - (perf_counter() - started))
                         if remaining else 0)


def score_abc(mesh, reference):
    center = reference.bounds.mean(axis=0)
    diagonal = float(np.linalg.norm(reference.extents))
    for item in (mesh, reference):
        item.apply_translation(-center)
        item.apply_scale(1 / diagonal)
    extent = reference.extents * (1 + 2 * FIXED_BOX_PADDING)
    lower = reference.bounds[0] - FIXED_BOX_PADDING * reference.extents
    for resolution in (VOXEL_RESOLUTION, 2 * VOXEL_RESOLUTION):
        spacing = extent / resolution
        offsets = np.arange(resolution) + 0.5
        axes = [lower[i] + offsets * spacing[i] for i in range(3)]
        pitch = float(spacing.max())
        truth = _mesh_contains_grid(reference, axes, pitch)
        if truth.any():
            break
    if not truth.any():
        return dict(score_status="reference_empty", grid_resolution=resolution, reference_voxels=0)
    details = dict(grid_resolution=resolution, reference_voxels=int(truth.sum()))
    if not mesh.is_watertight:
        return dict(details, score_status="prediction_open")
    mask = _mesh_contains_grid(mesh, axes, pitch)
    values = _occupancy_metrics(mask, truth, pitch, extra_relative_to_target=True)
    values.pop("voxel_pitch")
    surface, faces = trimesh.sample.sample_surface(reference, BOUNDARY_SAMPLES, seed=42)
    offset = reference.face_normals[faces] * BOUNDARY_OFFSET
    probes = np.vstack((surface - offset, surface + offset))
    target_pair = reference.contains(probes).reshape(2, -1)
    valid = target_pair[0] & ~target_pair[1]
    boundary = mesh.contains(probes).reshape(2, -1)
    values.update(voxel_spacing=spacing.tolist(), nonempty_on_grid=bool(mask.any()),
                  boundary_accuracy=float((boundary[0, valid] & ~boundary[1, valid]).mean())
                  if valid.any() else None)
    return dict(details, score_status="ok", fixed_voxel_metrics=values,
                valid_boundary_samples=int(valid.sum()))


def main():
    command = parser()
    command.add_argument("--project", type=Path, required=True)
    command.add_argument("--learned", action="store_true",
                         help="Use the strict classifier wrapper prepared by cadfit/learned.py")
    command.add_argument("--inner-workers", type=int, default=4)
    command.add_argument("--manifest", type=Path, default=MANIFEST)
    command.add_argument("--dataset", choices=("notebook", "abc"), default="notebook")
    command.add_argument("--reconstruction-timeout", type=int)
    args = command.parse_args()
    if args.inner_workers < 1 or args.timeout < 1 or not 0 <= args.worker < args.workers:
        command.error("workers and timeout must be positive, with a valid worker index")
    if args.reconstruction_timeout is not None and not 0 < args.reconstruction_timeout < args.timeout:
        command.error("--reconstruction-timeout must be positive and below --timeout")
    project = args.project.resolve()
    args.output = args.output.resolve()
    sys.path.insert(0, str(project))
    from refine_edges import load_solid_from_script

    env = {key: value for key, value in os.environ.items() if not key.startswith("CADFIT_")}
    env.update(CADFIT_INNER_WORKERS=str(args.inner_workers), CADFIT_SEED="0",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")

    def reconstruct(source, output, timing):
        reference = trimesh.load(source, force="mesh", merge_norm=True, merge_tex=True)
        model_id = output.name
        input_dir = output / "input"
        input_dir.mkdir(exist_ok=True)
        input_stl = input_dir / f"{model_id}.stl"
        cached = output / "cadfit" / model_id / "final_iou.json"
        resume = args.learned and cached.is_file()
        if resume:
            if input_stl.read_bytes() != reference.export(file_type="stl"):
                raise ValueError("Cached CADFit input differs from source")
            if "FILTER_COMPLETED" not in (output / "filter.log").read_text():
                raise ValueError("Missing learned filter confirmation")
        else:
            reference.export(input_stl)
        # CADFit centers and scales the STL reference. Derive the inverse from
        # the STL itself to account for its float32 vertex coordinates.
        stl = trimesh.load(input_stl, force="mesh")
        center = stl.bounds.mean(axis=0)
        scale = float(stl.extents.max() / 2)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("CADFit input must have a finite, positive extent")

        native_dir = output / "cadfit"
        started = perf_counter()
        if resume:
            native = json.loads(cached.read_text())
            timing["recovered_native"] = True
        else:
            try:
                native = run_cadfit(project, input_dir, native_dir, env, model_id, args.learned)
            finally:
                timing["cadfit_wall_seconds"] = perf_counter() - started
                if args.learned:
                    (output / "scratch_path.txt").unlink(missing_ok=True)
        if "duration" not in native:
            raise ValueError(native.get("note", "Incomplete CADFit output"))
        timing["cadfit_seconds"] = native["duration"]
        native_case = native_dir / model_id
        result_path = native_case / "best_greedy_parallel_iterative"
        script = output / "reconstruction.py"
        shutil.copyfile(result_path.with_suffix(".py"), script)
        mesh = trimesh.load(result_path.with_suffix(".stl"), force="mesh")
        mesh.apply_scale(scale)
        mesh.apply_translation(center)
        mesh.export(output / "reconstruction.obj", digits=17)
        write_json(output / "transform.json", dict(source_center=center.tolist(),
                                                   program_to_world_scale=scale))

        result = load_solid_from_script(str(script))
        solids = result.solids().vals() if isinstance(result, cq.Workplane) else []
        if not solids or not all(solid.isValid() and solid.Volume() > 0 for solid in solids):
            raise ValueError("CADFit program did not reproduce valid solids")
        shape = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
        cq.exporters.export(shape.scale(scale).translate(tuple(center)),
                            str(output / "reconstruction.step"))
        return mesh, reference, dict(cadfit_iou=native["final_iou"],
                                     iterations=native["num_iterations"], solids=len(solids),
                                     reference_watertight=bool(reference.is_watertight))

    def score_notebook(mesh, reference):
        surface = evaluate_mesh_surface(mesh, reference, sample_count=8192, seed=0)
        voxel = {}
        voxel_errors = {}
        for resolution in (48, 96):
            try:
                voxel[resolution] = evaluate_mesh_voxels(mesh, reference, resolution)
            except ValueError as error:
                voxel_errors[resolution] = str(error)
        return dict(score_status="ok" if not voxel_errors else "partial",
                    surface_metrics=surface, voxel_metrics=voxel, voxel_errors=voxel_errors)

    def predict(source, output):
        timing = {}
        started = perf_counter()
        try:
            with reconstruction_budget(args.reconstruction_timeout):
                mesh, reference, details = reconstruct(source, output, timing)
        finally:
            key = "recovery_seconds" if timing.get("recovered_native") else "reconstruction_seconds"
            timing[key] = perf_counter() - started
            write_json(output / "timing.json", timing)
        started = perf_counter()
        score = score_abc if args.dataset == "abc" else score_notebook
        try:
            details.update(score(mesh, reference))
        except Exception as error:
            details.update(score_status="timeout" if isinstance(error, TimeoutError) else "failed",
                           score_error=f"{type(error).__name__}: {error}",
                           score_traceback=traceback.format_exc())
        finally:
            timing["scoring_seconds"] = perf_counter() - started
            write_json(output / "timing.json", timing)
        return dict(details, **timing)

    run_cases(args, predict, args.manifest)


if __name__ == "__main__":
    main()
