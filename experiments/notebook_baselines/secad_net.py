"""Apply the official SECAD-Net pretrained autoencoder to source mesh occupancy."""

import json
from pathlib import Path
import sys

import mcubes
import numpy as np
import torch
import trimesh

from common import parser, run_cases, write_json


def main():
    command = parser()
    command.add_argument("--project", type=Path, required=True)
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--resolution", type=int, default=128)
    command.add_argument("--threshold", type=float, default=0.5)
    command.add_argument("--field-padding", type=float, default=0.0)
    args = command.parse_args()
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from csg.csg_core.validation import _mesh_contains_grid

    sys.path.insert(0, str(args.project))
    from model import Decoder, Encoder, Generator

    specs = json.loads((args.checkpoint.parent.parent / "specs.json").read_text())
    primitive_count = specs["NumPrimitives"]
    state = torch.load(str(args.checkpoint), map_location="cpu")
    encoder = Encoder().cuda().eval()
    decoder = Decoder(num_primitives=primitive_count).cuda().eval()
    generator = Generator(num_primitives=primitive_count, sharpness=150).cuda().eval()
    for module, name in ((encoder, "encoder"), (decoder, "decoder"), (generator, "generator")):
        module.load_state_dict(state[name + "_state_dict"])
    width = 1 + 2 * args.field_padding
    coords = ((np.arange(args.resolution, dtype=np.float32) + 0.5) / args.resolution - 0.5) * width
    grid = np.stack(np.meshgrid(coords, coords, coords, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = torch.from_numpy(grid).cuda()

    @torch.no_grad()
    def predict(source, output):
        mesh = trimesh.load(str(source), force="mesh")
        center = mesh.bounds.mean(axis=0)
        scale = float(mesh.extents.max())
        mesh.apply_translation(-center)
        mesh.apply_scale(1 / scale)
        axis = (np.arange(64) + 0.5) / 64 - 0.5
        occupancy = _mesh_contains_grid(mesh, (axis, axis, axis), 1 / 64)
        if not occupancy.any():
            raise ValueError("Source has no interior voxels at the required input resolution")
        voxels = torch.as_tensor(occupancy.reshape(1, 1, 64, 64, 64), device="cuda").float()
        code = encoder(voxels)
        params = decoder(code)
        field = [
            generator(points.unsqueeze(0), params, code)[0].reshape(-1).cpu().numpy()
            for points in grid.split(32768)
        ]
        field = np.concatenate(field).reshape((args.resolution,) * 3)
        lo, hi = float(field.min()), float(field.max())
        if not lo < args.threshold < hi:
            raise ValueError(f"Occupancy range [{lo:.4f}, {hi:.4f}] does not cross {args.threshold}")
        verts, faces = mcubes.marching_cubes(field, args.threshold)
        verts = ((verts + 0.5) / args.resolution - 0.5) * width * scale + center
        mesh = trimesh.Trimesh(verts, faces, process=False)
        if mesh.volume < 0:
            mesh.invert()
        mesh.export(str(output / "reconstruction.obj"))
        write_json(output / "primitives.json", {
            "normalized_parameters": params[0].T.cpu().tolist(),
            "source_center": center.tolist(),
            "source_scale": scale,
        })
        np.save(str(output / "latent.npy"), code[0].cpu().numpy())
        return dict(input_resolution=64, grid_resolution=args.resolution, threshold=args.threshold,
                    field_padding=args.field_padding,
                    primitives=primitive_count, per_shape_finetuning_steps=0,
                    checkpoint=str(args.checkpoint))

    run_cases(args, predict)


if __name__ == "__main__":
    main()
