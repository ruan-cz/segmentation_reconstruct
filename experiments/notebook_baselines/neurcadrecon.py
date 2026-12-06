"""Fit official NeurCADRecon network and loss to each Notebook point cloud."""

import argparse
from pathlib import Path
import sys

import mcubes
import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from common import parser, run_cases, sample_points


@torch.no_grad()
def extract_zero_surface(decoder, lower, upper, resolution):
    """Extend faces that cut the zero surface while preserving the cell size."""
    if resolution < 2:
        raise ValueError("Extraction resolution must be at least 2")
    origin = np.array(lower, dtype=float, copy=True)
    spacing = (upper - lower) / (resolution - 1)
    dims = np.full(3, resolution)
    device = next(decoder.parameters()).device

    for expansions in range(3):
        axes = [lo + np.arange(n, dtype=np.float32) * step
                for lo, step, n in zip(origin, spacing, dims)]
        queries = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        values = [decoder(chunk.to(device), None).reshape(-1).cpu().numpy()
                  for chunk in torch.from_numpy(queries.astype(np.float32, copy=False)).split(32768)]
        field = np.concatenate(values).reshape(tuple(dims))
        crossing = np.array([
            [face.min() <= 0 <= face.max() for face in
             (np.take(field, side, axis=axis) for axis in range(3))]
            for side in (0, -1)
        ])
        if not crossing.any() or expansions == 2:
            break
        padding = crossing.astype(int) * max(1, (resolution - 1) // 4)
        origin -= padding[0] * spacing
        dims += padding.sum(axis=0)

    if not np.isfinite(field).all() or not field.min() < 0 < field.max():
        raise ValueError("The fitted field has no finite zero-level surface")
    verts, faces = mcubes.marching_cubes(field, 0)
    info = dict(extraction_grid_shape=dims.tolist(), extraction_expansions=expansions,
                extraction_boundary_crossings=crossing.tolist())
    return verts * spacing + origin, faces, info


def main():
    command = parser()
    command.add_argument("--project", type=Path, required=True)
    command.add_argument("--iterations", type=int, default=600)
    command.add_argument("--batch-points", type=int, default=2048)
    command.add_argument("--resolution", type=int, default=128)
    args = command.parse_args()
    sys.path.insert(0, str(args.project))
    sys.path.insert(0, str(args.project / "surface_reconstruction"))
    from models import MorseLoss, Network
    from surface_recon_args import add_args

    settings = add_args(argparse.ArgumentParser()).parse_args([])

    def predict(source, output):
        mesh, world, faces = sample_points(source, 20000, settings.seed)
        torch.manual_seed(settings.seed)
        rng = np.random.RandomState(settings.seed)
        center = world.mean(axis=0)
        scale = float(np.max(np.abs(world - center)))
        points = ((world - center) / scale).astype(np.float32)
        normals = mesh.face_normals[faces]
        sigma = cKDTree(points).query(points, k=51, workers=1)[0][:, -1:]
        model = Network(in_dim=3, decoder_hidden_dim=settings.decoder_hidden_dim, nl=settings.nl,
                        decoder_n_hidden_layers=settings.decoder_n_hidden_layers,
                        init_type=settings.init_type, sphere_init_params=settings.sphere_init_params,
                        udf=settings.udf).cuda()
        loss = MorseLoss(weights=list(settings.loss_weights), loss_type=settings.loss_type,
                         div_decay=settings.morse_decay, div_type=settings.morse_type,
                         bidirectional_morse=settings.bidirectional_morse, udf=settings.udf)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
        for step in range(args.iterations):
            ids = rng.choice(len(points), args.batch_points, replace=False)
            surface = points[ids]
            near = surface + sigma[ids] * rng.randn(*surface.shape)
            uniform = rng.uniform(-1.1, 1.1, size=surface.shape)
            on, off, nearby, normal = [
                torch.as_tensor(x[None], device="cuda", dtype=torch.float32)
                for x in (surface, uniform, near, normals[ids])
            ]
            on.requires_grad_()
            off.requires_grad_()
            nearby.requires_grad_()
            optimizer.zero_grad()
            values = model(off, on, near_points=nearby)
            terms, _ = loss(values, on, off, normal, near_points=nearby)
            terms["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip_norm)
            optimizer.step()
            loss.update_morse_weight(step, args.iterations, settings.decay_params)

        model.eval()
        low, high = points.min(axis=0) - 0.1, points.max(axis=0) + 0.1
        verts, faces, info = extract_zero_surface(model.decoder, low, high, args.resolution)
        rebuilt = trimesh.Trimesh(verts * scale + center, faces, process=False)
        if rebuilt.volume < 0:
            rebuilt.invert()
        rebuilt.export(str(output / "reconstruction.obj"))
        return dict(iterations=args.iterations, batch_points=args.batch_points,
                    surface_samples=len(points), grid_resolution=args.resolution, seed=settings.seed,
                    **info)

    run_cases(args, predict)


if __name__ == "__main__":
    main()
