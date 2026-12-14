"""Score a separate occupancy-field mesh for an already exported D²CSG program."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import subprocess
import time

import numpy as np
import trimesh

from csg.csg_core.validation import evaluate_mesh_surface, evaluate_mesh_voxels
from experiments.d2csg.run import archive_artifact, archive_summary, execute
from experiments.notebook_baselines.common import write_json


def run_case(item, args, manifest):
    source = args.native / item["id"] / "csg.npz"
    output = args.output / item["id"]
    report_path = output / "report.json"
    if report_path.is_file():
        return
    output.mkdir(parents=True, exist_ok=True)
    native_report = source.with_name("report.json")
    report = dict(item, mode="field_recheck", status="failed", resolution=args.resolution,
                  native_report_path=str(native_report))
    try:
        native = json.loads(native_report.read_text())
        report.update(checkpoint=native["checkpoint"], checkpoint_sha256=native["checkpoint_sha256"],
                      native_run_mode=native["mode"])
        with tempfile.TemporaryDirectory(prefix=f"field-{item['id']}-", dir=args.scratch) as work:
            work = Path(work)
            mesh_data = work / "mesh.npz"
            report["export_seconds"] = execute(
                [str(args.python), "-Bu", str(Path(__file__).with_name("field_mesh.py")),
                 str(source), str(mesh_data), "--resolution", str(args.resolution)],
                work, 240, output / "export.log")
            with np.load(mesh_data) as data:
                vertices = data["vertices"] * item["scale"] + np.asarray(item["center"])
                mesh = trimesh.Trimesh(vertices=vertices, faces=data["faces"])
        if mesh.volume < 0:
            mesh.invert()
        report["watertight"] = bool(mesh.is_watertight)
        report["is_volume"] = bool(mesh.is_volume)
        report["vertices"], report["faces"] = len(mesh.vertices), len(mesh.faces)
        path = output / "reconstruction.obj"
        with tempfile.TemporaryDirectory(prefix=f"obj-{item['id']}-", dir=args.scratch) as work:
            serialized = Path(work) / path.name
            serialized.write_text(trimesh.exchange.obj.export_obj(mesh, digits=17))
            archive_artifact(serialized, path, getattr(args, "artifacts", None), item["id"])
        mesh = trimesh.load_mesh(path, merge_norm=True, merge_tex=True)
        if mesh.is_volume != report["is_volume"] or mesh.is_watertight != report["watertight"]:
            raise ValueError("serialized mesh topology differs from the occupancy mesh")
        started = time.monotonic()
        reference = trimesh.load_mesh(item["source"], merge_norm=True, merge_tex=True)
        surface = evaluate_mesh_surface(mesh, reference)
        report.update(surface_metrics=surface, surface_distance_mean=surface["surface_distance_mean"],
                      surface_distance_mean_pct_bbox_diagonal=100*surface["surface_distance_mean"]/item["scale"],
                      shape_normal_consistency=surface["normal_consistency"],
                      status="ok" if mesh.is_volume and reference.is_volume else "volume_unavailable")
        if report["status"] == "ok":
            for resolution in (48, 96):
                metrics = evaluate_mesh_voxels(mesh, reference, resolution)
                report[f"metrics_{resolution}"] = metrics
                report[f"voxel_iou_{resolution}"] = metrics["voxel_iou"]
        report["scoring_seconds"] = time.monotonic()-started
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        report.update(error=f"{type(error).__name__}: {error}", status="failed")
    write_json(report_path, report)
    archive_summary(args.output, manifest)
    print(item["id"], report["status"], report.get("voxel_iou_96"), report.get("error", ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--sample", action="append")
    args = parser.parse_args()
    args.native = args.native.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.scratch = args.scratch.resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())["samples"]
    if args.sample:
        manifest = [item for item in manifest if item["id"] in args.sample]
        if len(manifest) != len(set(args.sample)):
            parser.error("unknown case in --sample")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda case: run_case(case, args, manifest), manifest))


if __name__ == "__main__":
    main()
