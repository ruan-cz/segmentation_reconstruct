"""CSG occupancy evaluation and geometry validation."""

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from . import candidates as candidate_module


def _node_bounds(node):
    operation = node["op"]
    if operation == "UNION":
        bounds = [_node_bounds(child) for child in node["children"]]
        return np.stack(
            [
                np.min([item[0] for item in bounds], axis=0),
                np.max([item[1] for item in bounds], axis=0),
            ]
        )
    if operation == "INTERSECTION":
        bounds = [_node_bounds(child) for child in node["children"]]
        lower = np.max([item[0] for item in bounds], axis=0)
        upper = np.min([item[1] for item in bounds], axis=0)
        return np.stack([lower, np.maximum(lower, upper)])
    if operation == "DIFFERENCE":
        return _node_bounds(node["children"][0])
    if operation == "EMPTY":
        return np.zeros((2, 3))
    candidate = candidate_module.PrimitiveCandidate(
        operation,
        node["parameters"],
        node.get("patch_ids", []),
        0.0,
        0.0,
    )
    return candidate_module.primitive_bounds(candidate)


def csg_contains(node, points):
    """Evaluate whether each point lies inside a CSG IR node."""
    operation = node["op"]
    if operation == "EMPTY":
        return np.zeros(len(points), dtype=bool)
    if operation == "UNION":
        return np.any([csg_contains(child, points) for child in node["children"]], axis=0)
    if operation == "INTERSECTION":
        return np.all([csg_contains(child, points) for child in node["children"]], axis=0)
    if operation == "DIFFERENCE":
        inside = csg_contains(node["children"][0], points)
        for child in node["children"][1:]:
            inside &= ~csg_contains(child, points)
        return inside
    return candidate_module.primitive_contains(operation, node["parameters"], points)


def _mesh_contains_grid(target_mesh, axes, pitch):
    """Classify grid centers with one ray per XY column instead of per voxel."""
    shape = tuple(len(axis) for axis in axes)
    xy = np.stack(np.meshgrid(axes[0], axes[1], indexing="ij"), axis=-1).reshape(-1, 2)
    occupancy = np.zeros((len(xy), shape[2]), dtype=bool)
    bounds = target_mesh.bounds
    in_bounds = np.all((xy >= bounds[0, :2]) & (xy <= bounds[1, :2]), axis=1)
    ray_columns = np.flatnonzero(in_bounds)
    if not len(ray_columns):
        return occupancy.reshape(-1)

    origins = np.column_stack(
        (xy[ray_columns], np.full(len(ray_columns), bounds[0, 2] - pitch))
    )
    directions = np.tile([0.0, 0.0, 1.0], (len(origins), 1))
    locations, ray_indices, _ = target_mesh.ray.intersects_location(
        origins, directions, multiple_hits=True
    )
    if not len(ray_indices):
        return occupancy.reshape(-1)
    order = np.lexsort((locations[:, 2], ray_indices))
    heights = locations[order, 2]
    ray_indices = ray_indices[order]
    indices, starts, counts = np.unique(
        ray_indices, return_index=True, return_counts=True
    )
    for ray_index, start, count in zip(indices, starts, counts):
        crossings = heights[start : start + count]
        crossings = crossings[np.r_[True, np.diff(crossings) > pitch * 1e-6]]
        # A closed mesh has an even number of crossings. A grazing ray may
        # touch an edge or vertex; check only those ambiguous columns exactly.
        column = ray_columns[ray_index]
        if len(crossings) % 2:
            column_points = np.column_stack(
                (np.repeat(xy[column][None, :], shape[2], axis=0), axes[2])
            )
            occupancy[column] = target_mesh.contains(column_points)
        else:
            occupancy[column] = np.searchsorted(
                crossings, axes[2], side="right"
            ) % 2 == 1
    return occupancy.reshape(-1)


def _voxel_axes(bounds, resolution, maximum_voxels=None):
    extent = bounds[1] - bounds[0]
    pitch = max(np.max(extent) / resolution, candidate_module.EPSILON)
    counts = np.maximum(1, np.ceil(extent / pitch).astype(int))
    while maximum_voxels is not None and int(np.prod(counts)) > maximum_voxels:
        pitch *= 1.1
        counts = np.maximum(1, np.ceil(extent / pitch).astype(int))
    axes = [bounds[0, axis] + (np.arange(counts[axis]) + 0.5) * pitch for axis in range(3)]
    return axes, pitch


def _occupancy_metrics(predicted, target, pitch, *, extra_relative_to_target=False):
    intersection = np.count_nonzero(predicted & target)
    union = np.count_nonzero(predicted | target)
    target_count = max(np.count_nonzero(target), 1)
    predicted_count = max(np.count_nonzero(predicted), 1)
    return {
        "voxel_iou": float(intersection / max(union, 1)),
        "missing_volume_ratio": float(
            np.count_nonzero(target & ~predicted) / target_count
        ),
        "extra_volume_ratio": float(
            np.count_nonzero(predicted & ~target)
            / (target_count if extra_relative_to_target else predicted_count)
        ),
        "volume_consistency": float(
            min(target_count, predicted_count) / max(target_count, predicted_count)
        ),
        "voxel_pitch": float(pitch),
    }


def evaluate_mesh_voxels(predicted_mesh, target_mesh, voxel_resolution=48):
    """Compare closed meshes on the same grid without repairing their geometry.

    Both material ratios use target occupancy as denominator, as specified by
    the experiment protocol. The legacy CSG validator uses predicted occupancy
    for its extra-material ratio.
    """
    if voxel_resolution < 1:
        raise ValueError("voxel_resolution must be positive")
    for name, mesh in (("prediction", predicted_mesh), ("target", target_mesh)):
        if not mesh.is_watertight or not len(mesh.faces):
            raise ValueError(f"{name} must be a nonempty watertight mesh")
    bounds = np.stack(
        [
            np.minimum(target_mesh.bounds[0], predicted_mesh.bounds[0]),
            np.maximum(target_mesh.bounds[1], predicted_mesh.bounds[1]),
        ]
    )
    axes, pitch = _voxel_axes(bounds, voxel_resolution)
    predicted = _mesh_contains_grid(predicted_mesh, axes, pitch)
    target = _mesh_contains_grid(target_mesh, axes, pitch)
    if not target.any():
        raise ValueError("target has no occupied voxels at this resolution")
    return _occupancy_metrics(predicted, target, pitch, extra_relative_to_target=True)


def evaluate_mesh_surface(predicted_mesh, target_mesh, sample_count=8192, seed=0):
    """Measure symmetric sampled surface distances and absolute normal agreement."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if not (predicted_mesh.area > 0 and target_mesh.area > 0):
        raise ValueError("surface metrics require meshes with positive area")
    rng = np.random.default_rng(seed)
    predicted, predicted_faces = trimesh.sample.sample_surface(
        predicted_mesh, sample_count, seed=rng
    )
    target, target_faces = trimesh.sample.sample_surface(
        target_mesh, sample_count, seed=rng
    )
    pred_to_target, target_indices = cKDTree(target).query(predicted)
    target_to_pred, predicted_indices = cKDTree(predicted).query(target)
    predicted_normals = predicted_mesh.face_normals[predicted_faces]
    target_normals = target_mesh.face_normals[target_faces]
    pred_agreement = np.abs(np.einsum("ij,ij->i", predicted_normals, target_normals[target_indices]))
    target_agreement = np.abs(np.einsum("ij,ij->i", target_normals, predicted_normals[predicted_indices]))
    return {
        "surface_distance_mean": float((pred_to_target.mean() + target_to_pred.mean()) / 2),
        "surface_distance_p95": float(np.quantile(np.r_[pred_to_target, target_to_pred], 0.95)),
        "normal_consistency": float((pred_agreement.mean() + target_agreement.mean()) / 2),
        "sample_count_per_mesh": sample_count,
        "seed": seed,
    }


def validate_csg(
    csg_ir,
    selected_candidates,
    results,
    target_mesh=None,
    voxel_resolution=48,
    maximum_voxels=180000,
):
    """Measure patch coverage and, optionally, approximate voxel agreement."""
    covered = {patch for candidate in selected_candidates for patch in candidate.patch_ids}
    patch_ids = {int(result.get("patch_index", index)) for index, result in enumerate(results)}
    patch_area = {
        int(result.get("patch_index", index)): float(result.get("area", result["mesh"].area))
        for index, result in enumerate(results)
    }
    total_area = max(sum(patch_area.values()), candidate_module.EPSILON)
    report = {
        "surface_coverage": float(
            sum(patch_area.get(index, 0.0) for index in covered) / total_area
        ),
        "missing_patch_ids": sorted(patch_ids - covered),
        "mean_fitting_error": (
            float(
                np.mean(
                    [candidate.fitting_error for candidate in selected_candidates]
                )
            )
            if selected_candidates
            else np.inf
        ),
        "voxel_iou": None,
        "missing_volume_ratio": None,
        "extra_volume_ratio": None,
        "volume_consistency": None,
    }
    if target_mesh is None or csg_ir["op"] == "EMPTY":
        return report
    target_mesh = (
        target_mesh.dump(concatenate=True)
        if isinstance(target_mesh, trimesh.Scene)
        else target_mesh
    )
    bounds = np.stack(
        [
            np.minimum(target_mesh.bounds[0], _node_bounds(csg_ir)[0]),
            np.maximum(target_mesh.bounds[1], _node_bounds(csg_ir)[1]),
        ]
    )
    axes, pitch = _voxel_axes(bounds, voxel_resolution, maximum_voxels)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    predicted = csg_contains(csg_ir, grid)
    try:
        if not target_mesh.is_watertight:
            raise ValueError("open mesh requires voxel occupancy")
        target = _mesh_contains_grid(target_mesh, axes, pitch)
    except Exception:
        # Preserve the previous validation fallback for ray backends that
        # cannot process a particular mesh or degenerate column.
        voxel_grid = target_mesh.voxelized(pitch).fill()
        target = voxel_grid.is_filled(grid)
    report.update(_occupancy_metrics(predicted, target, pitch))
    return report


class CSGValidator:
    """Evaluate CSG occupancy and reconstruction quality."""

    contains = staticmethod(csg_contains)

    def __init__(self, voxel_resolution=48, maximum_voxels=180000):
        self.voxel_resolution = int(voxel_resolution)
        self.maximum_voxels = int(maximum_voxels)

    def validate(self, csg_ir, selected_candidates, results, target_mesh=None):
        return validate_csg(
            csg_ir,
            selected_candidates,
            results,
            target_mesh=target_mesh,
            voxel_resolution=self.voxel_resolution,
            maximum_voxels=self.maximum_voxels,
        )


__all__ = [
    "CSGValidator",
    "csg_contains",
    "evaluate_mesh_surface",
    "evaluate_mesh_voxels",
    "validate_csg",
]
