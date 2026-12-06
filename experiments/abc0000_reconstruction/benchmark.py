"""Fixed-cohort ABC evaluation for Point2Cyl and automatic Seg→CSG."""

import argparse
import contextlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
from time import perf_counter, sleep
import traceback

import numpy as np
import trimesh


SEGMENTATION = dict(
    cut_mode="auto", pre_split_angle_degrees=83, primitive_fit_threshold=0.95,
    terminal_fit_threshold=0.97, vsa_max_proxies=50, vsa_max_iters=50,
    max_fragment_area_ratio=0.03, surface_cut_backend="mesh", parametric_fallback=True,
    visualize=False, verbose=False, visualize_selection=False, visualize_vsa=False,
)
VOXEL_RESOLUTION = 48
BOUNDARY_SAMPLES = 1024
BOUNDARY_OFFSET = 0.005
FIXED_BOX_PADDING = 0.25


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_manifest(path):
    return json.loads(path.read_text())["samples"]


def load_abc_mesh(source):
    return trimesh.load(source, force="mesh", merge_norm=True, merge_tex=True)


def valid_input(item):
    try:
        mesh = load_abc_mesh(item["source"])
        if (
            0 < len(mesh.faces) <= item["faces"]
            and np.isfinite(mesh.vertices).all()
            and mesh.is_volume
            and mesh.body_count == 1
        ):
            item["faces_loaded"] = len(mesh.faces)
            return item
    except (OSError, ValueError, TypeError):
        return None
    return None


def prepare(args):
    candidates = []
    catalog = args.abc / "reports/0000.jsonl"
    for line in catalog.read_text().splitlines():
        row = json.loads(line)
        if not 0 < row["faces"] <= args.max_faces:
            continue
        candidates.append(dict(
            id=row["model"], document=row["model"].split("_")[1],
            faces=row["faces"], source=str(args.abc / row["output_obj"]),
            sha256=row["obj_sha256"],
        ))
    candidates.sort(key=lambda row: row["id"])
    random.Random(args.seed).shuffle(candidates)
    with mp.Pool(args.workers) as pool:
        eligible = [row for row in pool.imap(valid_input, candidates, chunksize=8) if row]
    selected = eligible[:args.count]
    write_json(args.manifest, dict(
        dataset="ABC v00", chunk="0000", catalog=str(catalog), seed=args.seed,
        target_sample_count=args.count, maximum_faces=args.max_faces,
        input_filter="finite positive-volume watertight single-component triangle mesh after coincident vertex weld ignoring normal/texture seams",
        number_face_eligible=len(candidates), number_geometry_eligible=len(eligible),
        number_selected=len(selected), number_documents=len({r["document"] for r in selected}),
        segmentation=SEGMENTATION, per_case_timeout_seconds=120,
        voxel_resolution=VOXEL_RESOLUTION, boundary_samples=BOUNDARY_SAMPLES,
        boundary_normal_offset_in_gt_diagonals=BOUNDARY_OFFSET,
        samples=selected,
    ))
    print(f"selected={len(selected)}, eligible={len(eligible)}, face_eligible={len(candidates)}")


def normalized_input(item):
    mesh = load_abc_mesh(item["source"])
    center = mesh.bounds.mean(axis=0)
    scale = float(np.linalg.norm(mesh.extents))
    mesh.apply_translation(-center)
    mesh.apply_scale(1 / scale)
    return mesh, center, scale


def timeout_handler(_signal, _frame):
    raise TimeoutError("per-case time budget exceeded")


@contextlib.contextmanager
def reserve_case_time(seconds):
    remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    if remaining <= seconds:
        yield False
        return
    started = perf_counter()
    signal.setitimer(signal.ITIMER_REAL, remaining - seconds)
    try:
        yield True
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, remaining - (perf_counter() - started)))


def refine_ours(ir, mesh, candidates):
    from csg.csg_core.boolean import _candidate_to_ir
    from csg.csg_core.refinement import refine_csg_with_mesh

    fallbacks = (
        _candidate_to_ir(candidate) for candidate in candidates
        if candidate.operation == "ADD" and not candidate.metadata.get("transition")
    )
    remaining, _ = signal.getitimer(signal.ITIMER_REAL)
    if 0.0 < remaining <= 1.0:
        return ir
    try:
        with reserve_case_time(0.75) as reserved:
            return refine_csg_with_mesh(ir, mesh, fallbacks)
    except TimeoutError:
        if not reserved:
            raise
        return ir


def _reconstruct_segmented(mesh):
    from cutting.hierarchical import mesh_segment
    from patch_segment.core import pre_split
    from utils.mesh_utils import merge_segmented_objects
    from csg.csg_reconstruction import (
        classify_boolean_operations, generate_primitive_candidates, reconstruct_csg_tree,
    )
    from csg.graph_construct import prepare_patch_graph

    v, f = mesh.vertices.copy(), mesh.faces.copy()
    started = perf_counter()
    patches, _, _ = pre_split(
        v, f, use_vsa=False, verbose=False, feature_angle_degrees=83,
        primitive_fit_threshold=0.95,
    )
    objects = mesh_segment(v, f, patch2f=patches, input_fn=None, **SEGMENTATION)
    seg_v, seg_f, labels = merge_segmented_objects(objects)
    seg_seconds = perf_counter() - started
    seg = trimesh.Trimesh(seg_v, seg_f, process=False)
    seg.merge_vertices(merge_tex=True, merge_norm=True)
    seg.visual.face_colors = np.column_stack((
        labels % 256, (labels // 256) % 256, labels // 65536,
    )).astype(np.uint8)
    _, _, results, graph = prepare_patch_graph(seg, min_faces=1)
    candidates = generate_primitive_candidates(results, graph, include_torus=True)
    classify_boolean_operations(candidates, results)
    ir, selected, _ = reconstruct_csg_tree(candidates, results)
    return ir, candidates, dict(
        parts=len(objects), patches=int(len(np.unique(labels))), primitives=len(selected),
        segmentation_seconds=seg_seconds, csg_seconds=perf_counter() - started - seg_seconds,
    )


def reconstruct_ours(item, output):
    np.random.seed(13)
    mesh, _, _ = normalized_input(item)
    initial_ir, candidates, details = _reconstruct_segmented(mesh)
    started = perf_counter()
    ir = refine_ours(initial_ir, mesh, candidates)
    details.update(
        reconstruction_path="segmented", mesh_refined=ir is not initial_ir,
        csg_seconds=details["csg_seconds"] + perf_counter() - started,
    )
    if ir["op"] == "EMPTY":
        raise ValueError("empty CSG")
    write_json(output / "csg.json", ir)
    return details


def reconstruct_source_profile(item, output):
    mesh, _, _ = normalized_input(item)
    ir = refine_ours({"op": "EMPTY", "children": []}, mesh, ())
    if ir["op"] == "EMPTY":
        raise ValueError("No source profile passed the volume and boundary checks")
    write_json(output / "csg.json", ir)
    return dict(reconstruction_path="source_profile", mesh_refined=True)


def pair_scores(item, output, fixed_box=False):
    from csg.csg_core.validation import (
        _mesh_contains_grid, _node_bounds, _occupancy_metrics, _voxel_axes, csg_contains,
    )

    target, center, scale = normalized_input(item)
    other_cases = output.parent.parent
    ours = other_cases / "ours" / item["id"]
    point = other_cases / "point2cyl" / item["id"]
    reports = {label: json.loads((path / "report.json").read_text())
               for label, path in (("ours", ours), ("point2cyl", point))}
    bounds = [target.bounds]
    ir = None
    prediction = None
    if reports["ours"]["status"] == "ok":
        ir = json.loads((ours / "csg.json").read_text())
        b = _node_bounds(ir)
        if np.isfinite(b).all():
            bounds.append(b)
        else:
            ir = None
    if reports["point2cyl"]["status"] == "ok":
        prediction = trimesh.load(point / "reconstruction.obj", force="mesh")
        prediction.apply_translation(-center)
        prediction.apply_scale(1 / scale)
        if prediction.is_watertight and len(prediction.faces) and np.isfinite(prediction.bounds).all():
            bounds.append(prediction.bounds)
        else:
            prediction = None
    shared = np.stack((np.min([b[0] for b in bounds], axis=0),
                       np.max([b[1] for b in bounds], axis=0)))
    spacing = None
    scoring_resolution = VOXEL_RESOLUTION
    if fixed_box:
        # Use a reference-defined domain and identical grids for both methods.
        # Per-axis spacing preserves sampling density in thin reference parts.
        extent = target.extents * (1 + 2 * FIXED_BOX_PADDING)
        lower = target.bounds[0] - FIXED_BOX_PADDING * target.extents
        for scoring_resolution in (VOXEL_RESOLUTION, 2 * VOXEL_RESOLUTION):
            spacing = extent / scoring_resolution
            offsets = np.arange(scoring_resolution) + 0.5
            axes = [lower[i] + offsets * spacing[i] for i in range(3)]
            pitch = float(spacing.max())
            truth = _mesh_contains_grid(target, axes, pitch)
            if truth.any():
                break
    else:
        axes, pitch = _voxel_axes(shared, VOXEL_RESOLUTION)
        truth = _mesh_contains_grid(target, axes, pitch)
    if not truth.any():
        raise ValueError("reference had no occupied cells on common grid")
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    cached_path = other_cases / "scores" / item["id"] / "report.json"
    cached = json.loads(cached_path.read_text()) if fixed_box and cached_path.exists() else {}
    cached_metrics = cached.get("metrics", {})
    needs_boundary = any(
        geometry is not None and cached_metrics.get(method) is None
        for method, geometry in (("ours", ir), ("point2cyl", prediction))
    )
    if needs_boundary:
        surface, faces = trimesh.sample.sample_surface(target, BOUNDARY_SAMPLES, seed=42)
        offsets = target.face_normals[faces] * BOUNDARY_OFFSET
        probes = np.vstack((surface - offsets, surface + offsets))
        target_pair = target.contains(probes).reshape(2, -1)
        valid = target_pair[0] & ~target_pair[1]
        valid_count = int(valid.sum())
    else:
        valid_count = cached.get("valid_boundary_samples", 0)
    scores = {}
    for label, geometry in (("ours", ir), ("point2cyl", prediction)):
        if geometry is None:
            scores[label] = None
            continue
        mask = csg_contains(ir, grid) if label == "ours" else _mesh_contains_grid(prediction, axes, pitch)
        values = _occupancy_metrics(mask, truth, pitch, extra_relative_to_target=True)
        values["nonempty_on_grid"] = bool(mask.any())
        if cached_metrics.get(label) is not None:
            values["boundary_accuracy"] = cached_metrics[label]["boundary_accuracy"]
        else:
            boundary = csg_contains(ir, probes) if label == "ours" else prediction.contains(probes)
            boundary = boundary.reshape(2, -1)
            values["boundary_accuracy"] = (
                float((boundary[0, valid] & ~boundary[1, valid]).mean()) if valid.any() else None
            )
        if fixed_box:
            values.pop("voxel_pitch")
            values["voxel_spacing"] = spacing.tolist()
        scores[label] = values
    return dict(
        metrics=scores, reference_voxels=int(truth.sum()), valid_boundary_samples=valid_count,
        grid_resolution=scoring_resolution,
    )


def run_case(task):
    stage, root, item, timeout = task
    output = root / stage / item["id"]
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "report.json"
    if result_path.is_file():
        return
    started = perf_counter()
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout)
    try:
        with (output / "run.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            if stage == "ours":
                details = reconstruct_ours(item, output)
            elif stage == "ours_profile":
                details = reconstruct_source_profile(item, output)
            else:
                details = pair_scores(item, output, fixed_box=stage == "scores_fixed")
        result = dict(status="ok", **details)
        (output / "run.log").unlink()
    except Exception as error:
        result = dict(status="timeout" if isinstance(error, TimeoutError) else "failed",
                      error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
    write_json(result_path, dict(id=item["id"], seconds=perf_counter() - started, **result))


def guarded_case(task):
    """Bound native code as well as Python code for one CPU evaluation."""
    stage, root, item, timeout = task
    started = perf_counter()
    pid = os.fork()
    if pid == 0:
        try:
            run_case(task)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    expired = False
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if perf_counter() - started > timeout + 1:
            expired = True
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status = os.waitpid(pid, 0)
            break
        sleep(0.1)
    result = root / stage / item["id"] / "report.json"
    if not result.is_file():
        result.parent.mkdir(parents=True, exist_ok=True)
        write_json(result, dict(
            id=item["id"], status="timeout" if expired else "failed",
            seconds=perf_counter() - started,
            error="hard case timeout" if expired else f"worker process failed with wait status {status}",
        ))


def run(args):
    items = read_manifest(args.manifest)
    if args.limit:
        items = items[:args.limit]
    if args.stage == "ours_profile":
        def failed_original(item):
            report = args.raw / "ours" / item["id"] / "report.json"
            return report.is_file() and json.loads(report.read_text())["status"] != "ok"

        items = [item for item in items if failed_original(item)]
    elif args.stage != "ours":
        items = [item for item in items if all(
            (args.raw / method / item["id"] / "report.json").exists()
            for method in ("ours", "point2cyl")
        )]
    tasks = [(args.stage, args.raw, item, args.timeout) for item in items
             if not (args.raw / args.stage / item["id"] / "report.json").exists()]
    with mp.Pool(args.workers, maxtasksperchild=24) as pool:
        for count, _ in enumerate(pool.imap_unordered(guarded_case, tasks), 1):
            if count % 20 == 0 or count == len(tasks):
                print(f"{args.stage} {count}/{len(tasks)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("prepare")
    command.add_argument("--abc", type=Path, required=True)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--count", type=int, default=1000)
    command.add_argument("--max-faces", type=int, default=20000)
    command.add_argument("--seed", type=int, default=20261130)
    command.add_argument("--workers", type=int, default=12)
    command.set_defaults(action=prepare)
    command = sub.add_parser("run")
    command.add_argument("--stage", choices=("ours", "ours_profile", "scores", "scores_fixed"), required=True)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--raw", type=Path, required=True)
    command.add_argument("--limit", type=int, default=0)
    command.add_argument("--workers", type=int, default=16)
    command.add_argument("--timeout", type=int, default=120)
    command.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
