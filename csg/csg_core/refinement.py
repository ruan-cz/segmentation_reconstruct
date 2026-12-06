"""Check limited CSG repairs against the input triangle mesh."""

from itertools import islice

import numpy as np
import trimesh

from .candidates import _matrix_to_euler_xyz, _orthogonal_basis
from .prismatic import (
    MIN_PROFILE_AGREEMENT,
    layered_prismatic_hypothesis,
    prismatic_hypotheses,
)
from .validation import _mesh_contains_grid, _node_bounds, csg_contains


def _boolean_repairs(node):
    """Omit one additive term, cutter, or intersection constraint."""
    operation = node["op"]
    children = node.get("children", ())
    if operation not in {"DIFFERENCE", "UNION", "INTERSECTION"} or len(children) < 2:
        return
    for index, child in enumerate(children):
        if operation != "DIFFERENCE" or index != 0:
            remaining = [*children[:index], *children[index + 1:]]
            yield remaining[0] if len(remaining) == 1 else {**node, "children": remaining}
    for index, child in enumerate(children):
        for edited in _boolean_repairs(child):
            yield {**node, "children": [*children[:index], edited, *children[index + 1:]]}


def _mesh_probes(mesh, bounds, resolution, samples, seed, relative_offset, *, adaptive=False):
    extent = bounds[1] - bounds[0]
    resolutions = (resolution, 2 * resolution) if adaptive else (resolution,)
    for count in resolutions:
        spacing = extent / count
        axes = [bounds[0, i] + (np.arange(count) + 0.5) * spacing[i] for i in range(3)]
        occupied = _mesh_contains_grid(mesh, axes, float(spacing.max()))
        if np.count_nonzero(occupied) >= 16:
            break
    else:
        return None
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    surface, faces = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    offset = relative_offset * np.linalg.norm(mesh.extents) * mesh.face_normals[faces]
    scales = (1.0, 0.25, 0.0625) if adaptive else (1.0,)
    for scale in scales:
        probes = np.vstack((surface - scale * offset, surface + scale * offset))
        inside, outside = mesh.contains(probes).reshape(2, -1)
        valid = inside & ~outside
        if np.count_nonzero(valid) >= 64:
            return grid, occupied, probes.reshape(2, samples, 3)[:, valid].reshape(-1, 3)
    return None


def _score(node, probes):
    grid, occupied, boundary = probes
    predicted = csg_contains(node, grid)
    iou = np.count_nonzero(occupied & predicted) / np.count_nonzero(occupied | predicted)
    inside, outside = csg_contains(node, boundary).reshape(2, -1)
    return np.array([iou, np.mean(inside & ~outside)])


def _improves(trial, original, empty):
    if empty:
        return bool(np.all(trial >= [0.90, 0.88]))
    gain = trial - original
    return bool(gain[0] >= 0.005 and gain[1] >= 0.0 and np.max(gain) >= 0.025)


def _extent_repair(original, mesh):
    """Clip overshoot using boxes that enclose every source vertex."""
    vertices = np.asarray(mesh.vertices)
    normals = mesh.face_normals
    scale = float(np.linalg.norm(mesh.extents))
    tolerance = 1e-7 * scale
    high, low = 0.01 * mesh.area, 1e-4 * mesh.area
    directions = []
    for face in np.argsort(-mesh.area_faces, kind="stable")[:96]:
        if mesh.area_faces[face] < low or len(directions) == 3:
            break
        axis = normals[face]
        if any(abs(float(axis @ previous)) > 1.0 - 1e-6 for previous in directions):
            continue
        offsets = vertices @ axis
        extreme = offsets.max()
        if extreme - offsets[mesh.faces[face, 0]] > tolerance:
            continue
        coplanar = (normals @ axis >= 1.0 - 1e-6) & (
            extreme - offsets[mesh.faces[:, 0]] <= tolerance
        )
        if mesh.area_faces[coplanar].sum() >= high:
            directions.append(axis)
    rotations = [np.eye(3)]
    rotations.extend(np.column_stack((*_orthogonal_basis(axis), axis)) for axis in directions)
    boxes = []
    for rotation in rotations:
        local = vertices @ rotation
        lower, upper = local.min(axis=0), local.max(axis=0)
        boxes.append({
            "op": "CUBE",
            "parameters": {
                "center": (((lower + upper) * 0.5) @ rotation.T).tolist(),
                "size": (upper - lower + 2 * tolerance).tolist(),
                "rotation": rotation.tolist(),
                "euler_xyz_degrees": _matrix_to_euler_xyz(rotation).tolist(),
            },
        })
    return {"op": "INTERSECTION", "children": [original, *boxes]}


def refine_csg_with_mesh(original, mesh, fallback_nodes=()):
    """Keep a repair only if two sets of input-mesh probes confirm the gain."""
    if not mesh.is_volume:
        return original
    padding = 0.25 * mesh.extents
    bounds = mesh.bounds + np.stack((-padding, padding))
    empty = original["op"] == "EMPTY"
    if empty:
        allowed_bounds = bounds
        exceeds_bounds = False
    else:
        original_bounds = _node_bounds(original)
        exceeds_bounds = bool(np.any(original_bounds[0] < bounds[0]) or np.any(original_bounds[1] > bounds[1]))
        allowed_bounds = np.stack((
            np.minimum(bounds[0], original_bounds[0]),
            np.maximum(bounds[1], original_bounds[1]),
        ))
    try:
        training = _mesh_probes(mesh, bounds, resolution=20, samples=384, seed=13, relative_offset=0.004)
        profiles = None
        layered = None
        adaptive_training = training is None
        if adaptive_training:
            profiles = list(prismatic_hypotheses(mesh, max_directions=16))
            if not profiles:
                layered = layered_prismatic_hypothesis(mesh)
                if layered is None:
                    return original
            training = _mesh_probes(
                mesh, bounds, resolution=20, samples=384, seed=13, relative_offset=0.004, adaptive=True,
            )
            if training is None:
                return original
        initial = _score(original, training)
        if np.all(initial >= 0.95):
            return original
        if profiles is None:
            profiles = list(prismatic_hypotheses(mesh, max_directions=16))
        if layered is None and initial[0] < 0.5:
            layered = layered_prismatic_hypothesis(mesh)
        if layered is not None:
            profiles.append((layered, False))
        profile_certified = {id(node): exact for node, exact in profiles}
        hypotheses = []
        if not adaptive_training:
            if empty:
                hypotheses.extend(islice(fallback_nodes, 8))
            else:
                hypotheses.extend(islice(_boolean_repairs(original), 24))
                if initial[0] < 0.8 or exceeds_bounds:
                    hypotheses.append(_extent_repair(original, mesh))
        hypotheses.extend(node for node, _ in profiles)
        contenders = []
        for node in hypotheses:
            lower, upper = _node_bounds(node)
            if not np.all(np.isfinite([lower, upper])):
                continue
            if np.any(lower < allowed_bounds[0]) or np.any(upper > allowed_bounds[1]):
                continue
            score = _score(node, training)
            if _improves(score, initial, empty):
                contenders.append((node, score))
        if not contenders:
            return original
        confirmation = _mesh_probes(
            mesh, bounds, resolution=36, samples=768, seed=29, relative_offset=0.005, adaptive=adaptive_training,
        )
        adaptive_confirmation = adaptive_training or confirmation is None
        if confirmation is None and not adaptive_training:
            contenders = [(node, values) for node, values in contenders if id(node) in profile_certified]
            if contenders:
                confirmation = _mesh_probes(
                    mesh, bounds, resolution=36, samples=768, seed=29, relative_offset=0.005, adaptive=True,
                )
        if confirmation is None:
            return original
        baseline = _score(original, confirmation)
        best, best_total = original, float(baseline.sum())
        for node, training_score in contenders:
            score = _score(node, confirmation)
            # Smaller offsets resolve thin material. Require high agreement
            # on both probe sets for profiles without a complete sweep proof.
            if node is layered or (adaptive_confirmation and not profile_certified.get(id(node), False)):
                if np.any(training_score < MIN_PROFILE_AGREEMENT) or np.any(score < MIN_PROFILE_AGREEMENT):
                    continue
            total = float(score.sum())
            if _improves(score, baseline, empty) and total > best_total:
                best, best_total = node, total
        return best
    except (ImportError, ValueError, np.linalg.LinAlgError):
        return original
