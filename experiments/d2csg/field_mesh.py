"""Tessellate the exported D²CSG program without native mesh booleans."""

import argparse
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes


def component_fields(model):
    quadrics = model["quadrics"]
    blocks = []
    threshold = float(model["concave_level_set"])
    unused = model["unused_convex"].astype(bool)
    for name, start, offset in (("left_ops", 0, 0.), ("right_ops", quadrics.shape[1] // 2, threshold)):
        weights = model[name]
        first_component = 0 if start == 0 else len(unused) // 2
        active = np.flatnonzero(~unused[first_component:first_component+weights.shape[1]])
        indices = [np.flatnonzero(weights[:, component] > 0) for component in active]
        if any(not len(items) for items in indices):
            raise ValueError("active D²CSG component has no quadric terms")
        subset = np.unique(np.concatenate(indices)) if indices else np.empty(0, dtype=int)
        coefficients = quadrics[:, start + subset].copy()
        coefficients[6] -= offset
        coefficients /= np.maximum(np.linalg.norm(coefficients[:6], axis=0), 1e-8)
        blocks.append((coefficients, [np.searchsorted(subset, items) for items in indices]))
    if not blocks[0][1]:
        raise ValueError("CSG difference has no positive component")
    return blocks


def signed_field(points, blocks):
    features = np.column_stack((points**2, points, np.ones(len(points), dtype=points.dtype)))
    groups = []
    for coefficients, components in blocks:
        union = np.full(len(points), np.inf, dtype=points.dtype)
        values = features @ coefficients
        for component in components:
            union = np.minimum(union, values[:, component].max(axis=1))
        groups.append(union)
    return np.maximum(np.maximum(groups[0], -groups[1]), np.abs(points).max(axis=1) - 0.5)


def tessellate(model, resolution):
    blocks = component_fields(model)
    pitch = 1. / resolution
    axes = np.arange(resolution + 2, dtype=np.float32) * pitch - 0.5 - pitch / 2
    x, y = np.meshgrid(axes, axes, indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size, dtype=np.float32)))
    field = np.empty((len(axes),) * 3, dtype=np.float32)
    for k, z in enumerate(axes):
        points[:, 2] = z
        field[:, :, k] = signed_field(points, blocks).reshape(x.shape)
    if not (field.min() < 0 < field.max()):
        raise ValueError("CSG program has no surface in the export domain")
    vertices, faces, _, _ = marching_cubes(field, 0., allow_degenerate=False)
    return vertices * pitch + axes[0], faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resolution", type=int, default=192)
    args = parser.parse_args()
    with np.load(args.program) as model:
        vertices, faces = tessellate(model, args.resolution)
    np.savez(args.output, vertices=vertices, faces=faces)


if __name__ == "__main__":
    main()
