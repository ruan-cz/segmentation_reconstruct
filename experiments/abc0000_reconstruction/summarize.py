"""Summarize paired ABC scores and retain all attempted cases in CSV."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .benchmark import FIXED_BOX_PADDING, write_json


METHODS = ("ours", "point2cyl")
METRICS = ("voxel_iou", "missing_volume_ratio", "extra_volume_ratio", "boundary_accuracy")


def report(root, stage, sample):
    path = root / stage / sample / "report.json"
    return json.loads(path.read_text()) if path.exists() else {"status": "pending"}


def stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return dict(n=0, mean=None, median=None, sd=None)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None)


def is_valid(result):
    return result is not None and result["nonempty_on_grid"]


def paired_interval(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["document"]].append(row["ours_voxel_iou"] - row["point2cyl_voxel_iou"])
    if not grouped:
        return None
    sums = np.asarray([sum(group) for group in grouped.values()])
    counts = np.asarray([len(group) for group in grouped.values()])
    draws = np.random.default_rng(42).integers(len(grouped), size=(2000, len(grouped)))
    bootstrap = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(mean=float(sums.sum() / counts.sum()), ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                number_documents=len(grouped))


def summarize(manifest, raw, output, limit, score_stage="scores"):
    manifest = json.loads(manifest.read_text())
    cases = manifest.pop("samples")
    if limit:
        cases = cases[:limit]
    rows = []
    for case in cases:
        sample_id = case["id"]
        score = report(raw, score_stage, sample_id)
        row = dict(id=sample_id, document=case["document"], input_faces=case["faces_loaded"],
                   scores_status=score["status"], valid_boundary_samples=score.get("valid_boundary_samples"))
        for method in METHODS:
            result = report(raw, method, sample_id)
            geometry = score.get("metrics", {}).get(method)
            row[f"{method}_status"] = result["status"]
            row[f"{method}_error"] = result.get("error")
            row[f"{method}_seconds"] = result.get("seconds")
            row[f"{method}_primitives"] = result.get("primitives")
            row[f"{method}_valid"] = is_valid(geometry)
            for metric in METRICS:
                row[f"{method}_{metric}"] = geometry.get(metric) if geometry else None
        rows.append(row)
    scored = [row for row in rows if row["scores_status"] == "ok"]
    paired = [row for row in scored if all(row[f"{method}_valid"] for method in METHODS)]
    summary = dict(
        manifest=manifest, requested_prefix_count=len(rows),
        raw_root=str(raw), scored_pairs=len(scored), paired_valid_count=len(paired),
        score_domain=(
            f"reference bounding box padded by {FIXED_BOX_PADDING:.0%} per side per axis"
            if score_stage == "scores_fixed" else "bounding box union of reference and predictions"
        ),
        score_status=dict(Counter(row["scores_status"] for row in rows)),
        paired_iou_improvement=paired_interval(paired),
        methods={},
    )
    for method in METHODS:
        valid = [row for row in scored if row[f"{method}_valid"]]
        summary["methods"][method] = dict(
            reconstruction_status=dict(Counter(row[f"{method}_status"] for row in rows)),
            valid_geometry_count=len(valid),
            valid_fraction_of_scored=len(valid) / len(scored) if scored else None,
            valid_only={metric: stats([row[f"{method}_{metric}"] for row in valid]) for metric in METRICS},
            paired_valid={metric: stats([row[f"{method}_{metric}"] for row in paired]) for metric in METRICS},
            failure_as_zero_iou=stats([row[f"{method}_voxel_iou"] if row[f"{method}_valid"] else 0.0 for row in scored]),
            successful_wall_seconds=stats([row[f"{method}_seconds"] for row in valid]),
        )
    with output.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output.with_suffix(".json"), summary)
    for method, result in summary["methods"].items():
        print(method, result["reconstruction_status"], "valid", result["valid_geometry_count"],
              "IoU (paired valid)", result["paired_valid"]["voxel_iou"]["mean"],
              "IoU (failures=0)", result["failure_as_zero_iou"]["mean"])
    print("scored", len(scored), "paired valid", len(paired), "of", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--score-stage", choices=("scores", "scores_fixed"), default="scores")
    args = parser.parse_args()
    summarize(args.manifest, args.raw, args.output, args.limit, args.score_stage)
