"""Audit the archived ABC automatic CSGs and trial contour-based alternatives."""

import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
import signal

import numpy as np
from scipy.ndimage import binary_erosion
import trimesh

from csg.csg_core.prismatic import prismatic_hypotheses
from csg.csg_core.validation import _mesh_contains_grid, _node_bounds, _occupancy_metrics, csg_contains
from . import benchmark


def grid_scores(target, models, resolution):
    # The ABC volume domain. Surface IoU is the IoU of occupied cells with
    # at least one empty face-neighbor, on the very same anisotropic grid.
    spacing = (1 + 2 * benchmark.FIXED_BOX_PADDING) * target.extents / resolution
    lower = target.bounds[0] - benchmark.FIXED_BOX_PADDING * target.extents
    axes = [lower[i] + (np.arange(resolution) + 0.5) * spacing[i] for i in range(3)]
    truth = _mesh_contains_grid(target, axes, float(spacing.max()))
    if not truth.any():
        return None
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    shape = (resolution,) * 3
    truth_3d = truth.reshape(shape)
    shell = truth_3d & ~binary_erosion(truth_3d)
    output = []
    for model in models:
        mask = csg_contains(model, grid)
        predicted = mask.reshape(shape)
        surface = predicted & ~binary_erosion(predicted)
        values = _occupancy_metrics(mask, truth, spacing.max(), extra_relative_to_target=True)
        values["surface_iou"] = float(np.count_nonzero(surface & shell) / np.count_nonzero(surface | shell))
        output.append(values)
    return output


def surface_probes(target, models):
    surface, faces = trimesh.sample.sample_surface(target, benchmark.BOUNDARY_SAMPLES, seed=42)
    offset = target.face_normals[faces] * benchmark.BOUNDARY_OFFSET
    points = np.vstack((surface - offset, surface + offset))
    inside, outside = target.contains(points).reshape(2, -1)
    valid = inside & ~outside
    if not valid.any():
        return None
    predictions = [csg_contains(model, points).reshape(2, -1) for model in models]
    return [float((inside & ~outside)[valid].mean()) for inside, outside in predictions]


def compare(target, original, coarse=None):
    if coarse is None:
        coarse = grid_scores(target, [original], 48)
    resolution = 48 if coarse is not None else 96
    coarse = coarse if coarse is not None else grid_scores(target, [original], 96)
    if coarse is None:
        raise ValueError("reference occupancy is empty at 48 and 96")
    baseline = coarse[0]
    row = {"before": baseline, "resolution": resolution}
    alternatives = list(prismatic_hypotheses(target))
    if not alternatives:
        return row, None
    models = [original, *(model for model, _ in alternatives)]
    metrics = ("voxel_iou", "surface_iou")
    coarse = grid_scores(target, models, resolution)
    # Require strict gains on both measures, not just a fit to the silhouette.
    eligible = [i for i in range(1, len(models))
                if all(coarse[i][key] > coarse[0][key] for key in metrics)]
    row["hypotheses"] = len(alternatives)
    if not eligible:
        return row, None
    fine = grid_scores(target, models, 2 * resolution)
    if fine is None:
        return row, None
    probes = surface_probes(target, models)
    eligible = [i for i in eligible
                if all(fine[i][key] >= fine[0][key] for key in metrics)
                and probes is not None and probes[i] >= probes[0]]
    if not eligible:
        return row, None
    best = max(eligible, key=lambda i: tuple(fine[i][key] for key in metrics))
    row.update(after=coarse[best], before_fine=fine[0], after_fine=fine[best],
               before_probes=probes[0], after_probes=probes[best],
               exact_two_cap_sweep=alternatives[best - 1][1])
    return row, models[best]


def audit_case(task):
    item, archive, output, max_iou = task
    name = item["id"]
    folder = archive / name
    np.random.seed(13)
    try:
        signal.alarm(120)
        report = json.loads((folder / "report.json").read_text())
        if report["status"] != "ok":
            return {"id": name, "status": report["status"]}
        original = json.loads((folder / "csg.json").read_text())
        if not np.isfinite(_node_bounds(original)).all():
            raise ValueError("non-finite CSG bounds")
        target, _, _ = benchmark.normalized_input(item)
        coarse = grid_scores(target, [original], 48)
        resolution = 48
        if coarse is None:
            coarse = grid_scores(target, [original], 96)
            resolution = 96
        if coarse is None:
            raise ValueError("reference occupancy is empty at 48 and 96")
        # This cutoff only scopes the iteration cohort, never accepts a fit.
        # The same acceptance rule is used when checking Success controls.
        row = {"before": coarse[0], "resolution": resolution}
        if row["before"]["voxel_iou"] < max_iou:
            row, new = compare(target, original, coarse if resolution == 48 else None)
            if new is not None:
                dest = output / "proposals" / name
                dest.mkdir(parents=True)
                benchmark.write_json(dest / "csg.json", new)
        return {"id": name, "status": "ok", **row}
    except (OSError, ValueError, TimeoutError) as exc:
        return {"id": name, "status": "score_error", "error": str(exc)}
    finally:
        signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Directory containing the historical Ours cases")
    parser.add_argument("--output", type=Path, required=True, help="New directory; never overwrites the archive")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--max-iou", type=float, default=0.5, help="Only trial alternatives below this baseline volume IoU")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    tasks = [(item, args.archive, args.output, args.max_iou) for item in benchmark.read_manifest(args.manifest)]
    args.output.mkdir()
    signal.signal(signal.SIGALRM, benchmark.timeout_handler)
    with mp.Pool(args.workers) as pool:
        rows = list(pool.imap_unordered(audit_case, tasks))
    benchmark.write_json(args.output / "audit.json", sorted(rows, key=lambda row: row["id"]))
    print(dict(Counter(row["status"] for row in rows)), "improved:", sum("after" in row for row in rows))


if __name__ == "__main__":
    main()
