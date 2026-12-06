"""Evaluate saved D²CSG results from the repository root with
`python -m experiments.d2csg_results --help`.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import trimesh

from csg.csg_core.validation import evaluate_mesh_surface, evaluate_mesh_voxels


def _load_mesh(path):
    mesh = trimesh.load(path, force="mesh")
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"empty or nonfinite mesh: {path}")
    return mesh


def _render_scad(source, executable, timeout):
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError(f"OpenSCAD executable unavailable: {executable}")
    binary = str(Path(binary).resolve())
    with tempfile.TemporaryDirectory(prefix="d2csg-scad-") as directory:
        output = Path(directory) / "prediction.stl"
        env = os.environ.copy()
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        result = subprocess.run(
            [binary, "-o", str(output), str(source.resolve())],
            cwd=directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode or not output.is_file() or not output.stat().st_size:
            detail = (result.stderr or result.stdout).strip()[-1000:]
            raise RuntimeError(f"OpenSCAD did not export a mesh: {detail}")
        return _load_mesh(output)


def evaluate_d2csg_result(
    sample_id,
    results_dir,
    shapes_dir,
    *,
    representation,
    resolutions=(48, 96),
    surface_samples=8192,
    openscad="openscad",
    render_timeout=120,
):
    """Return a JSON-ready report for one D²CSG phase-3 sample.

    The shapes directory contains `<id>/model_normalized.obj`. Use `mesh`
    for native D²CSG exports and `scad` for the refitted basic primitives.
    """
    if not sample_id or Path(sample_id).name != sample_id or sample_id in {".", ".."}:
        raise ValueError(f"invalid sample ID: {sample_id!r}")
    if representation not in {"mesh", "scad"}:
        raise ValueError("representation must be mesh or scad")
    resolutions = tuple(dict.fromkeys(resolutions))
    if not resolutions or any(resolution < 1 for resolution in resolutions):
        raise ValueError("at least one positive voxel resolution is required")
    results_dir = Path(results_dir).resolve()
    stem = f"{sample_id}_stage_3"
    if representation == "mesh":
        prediction = results_dir / f"{stem}.obj"
        if not prediction.is_file():
            prediction = results_dir / stem / f"{stem}.obj"
    else:
        prediction = results_dir / stem / "final.scad"
    target = Path(shapes_dir).resolve() / sample_id / "model_normalized.obj"
    report = {
        "sample_id": sample_id,
        "representation": representation,
        "prediction_path": str(prediction),
        "target_path": str(target),
        "prediction_watertight": None,
        "prediction_is_volume": None,
        "target_watertight": None,
        "surface_metrics": None,
        "voxel_metrics": dict.fromkeys(resolutions),
        "status": "failed",
    }
    try:
        if not target.is_file():
            raise FileNotFoundError(f"normalized target missing: {target}")
        if not prediction.is_file():
            raise FileNotFoundError(f"prediction missing: {prediction}")
        reference = _load_mesh(target)
        report["target_watertight"] = bool(reference.is_watertight)
        mesh = (
            _render_scad(prediction, openscad, render_timeout)
            if representation == "scad"
            else _load_mesh(prediction)
        )
        report["prediction_watertight"] = bool(mesh.is_watertight)
        report["prediction_is_volume"] = bool(mesh.is_volume)
        report["surface_metrics"] = evaluate_mesh_surface(mesh, reference, surface_samples)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report["error"] = str(exc)
        return report
    if not (mesh.is_watertight and reference.is_watertight):
        report["status"] = "volume_unavailable"
        report["error"] = "volume metrics require closed prediction and target meshes"
        return report

    errors = {}
    for resolution in resolutions:
        try:
            report["voxel_metrics"][resolution] = evaluate_mesh_voxels(
                mesh, reference, resolution
            )
        except (ValueError, ImportError) as exc:
            errors[resolution] = str(exc)
    if errors:
        report["voxel_errors"] = errors
        report["status"] = "partial" if len(errors) < len(resolutions) else "failed"
    else:
        report["status"] = "ok"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_ids", nargs="+", help="D²CSG IDs, e.g. file_00023435")
    parser.add_argument("--results-dir", type=Path, required=True, help="D²CSG output directory")
    parser.add_argument("--shapes-dir", type=Path, required=True, help="normalized targets root")
    parser.add_argument("--representation", choices=("mesh", "scad"), required=True)
    parser.add_argument("--resolutions", type=int, nargs="+", default=(48, 96))
    parser.add_argument("--surface-samples", type=int, default=8192)
    parser.add_argument("--openscad", default="openscad", help="OpenSCAD executable")
    parser.add_argument("--render-timeout", type=int, default=120, help="SCAD timeout in seconds")
    args = parser.parse_args()
    if min(args.resolutions) < 1 or min(args.render_timeout, args.surface_samples) < 1:
        parser.error("resolutions, surface sample count and render timeout must be positive")
    reports = [
        evaluate_d2csg_result(
            sample_id,
            args.results_dir,
            args.shapes_dir,
            representation=args.representation,
            resolutions=args.resolutions,
            surface_samples=args.surface_samples,
            openscad=args.openscad,
            render_timeout=args.render_timeout,
        )
        for sample_id in args.sample_ids
    ]
    print(json.dumps(reports, indent=2, allow_nan=False))
    return int(any(report["status"] != "ok" for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
