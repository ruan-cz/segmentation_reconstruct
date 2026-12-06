"""Run official CAD-Recode or cadrille in point-cloud mode on Notebook meshes."""

import ast
import json
import math
from pathlib import Path
import types

import cadquery as cq
import numpy as np
import torch
from torch import nn
from transformers import AutoProcessor, AutoTokenizer, PreTrainedModel, Qwen2ForCausalLM, Qwen2Model
from transformers.modeling_outputs import CausalLMOutputWithPast
import trimesh

from common import parser, run_cases, sample_points, write_json


def load_recode(project):
    notebook = json.loads((project / "demo.ipynb").read_text())
    cell, = [cell for cell in notebook["cells"] if "class CADRecode(" in "".join(cell["source"])]
    definitions = ast.parse("".join(cell["source"]).replace(".bfloat16()", ".to(inputs_embeds.dtype)"))
    definitions.body = [node for node in definitions.body if isinstance(node, ast.ClassDef)]
    scope = globals().copy()
    exec(compile(definitions, str(project / "demo.ipynb"), "exec"), scope)
    return scope["CADRecode"]


def load_cadrille(project):
    path = project / "cadrille.py"
    module = types.ModuleType("cadrille_official")
    code = path.read_text().replace(".bfloat16()", ".to(inputs_embeds.dtype)")
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module.Cadrille, module.collate


def farthest_points(points, count):
    # Same deterministic start and Euclidean criterion as the demo's FPS.
    used = np.empty(count, dtype=int)
    distance = np.full(len(points), np.inf)
    index = 0
    for step in range(count):
        used[step] = index
        delta = points - points[index]
        np.minimum(distance, np.einsum("ij,ij->i", delta, delta), out=distance)
        index = int(distance.argmax())
    return points[used]


def export_code(code, output, center, scale):
    tree = ast.parse(code)
    modules = {"cadquery": cq, "math": math}
    scope = {
        "__builtins__": {f.__name__: f for f in
                         (abs, bool, enumerate, float, int, len, list, max, min,
                          range, round, sum, tuple, zip)},
        "cq": cq, "math": math,
    }
    body = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in modules:
                    raise ValueError("CAD program contains an unsupported import")
                scope[alias.asname or alias.name] = modules[alias.name]
        elif isinstance(node, ast.ImportFrom):
            if node.module not in modules or node.level:
                raise ValueError("CAD program contains an unsupported import")
            for alias in node.names:
                if alias.name.startswith("_") or alias.name in ("exporters", "importers", "occ_impl"):
                    raise ValueError("CAD program contains an unsupported import")
                scope[alias.asname or alias.name] = getattr(modules[node.module], alias.name)
        else:
            body.append(node)
    tree.body = body
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("CAD program contains a nested import")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr.lower().startswith(
                ("export", "import", "save", "load", "read", "write"))
            or node.attr in ("occ_impl", "wrapped")
        ):
            raise ValueError("CAD program contains an unsupported attribute")
    exec(compile(tree, str(output / "reconstruction.py"), "exec"), scope)
    shape = scope["r"]
    if isinstance(shape, cq.Workplane):
        shapes = shape.vals()
        shape = shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if not isinstance(shape, cq.Shape) or not shape.Solids():
        raise ValueError("CAD program did not produce a solid")
    vertices, faces = shape.tessellate(0.001, 0.1)
    world = np.asarray([v.toTuple() for v in vertices]) * scale + center
    mesh = trimesh.Trimesh(world, faces)
    if mesh.volume < 0:
        mesh.invert()
    mesh.export(str(output / "reconstruction.obj"))
    cq.exporters.export(shape.scale(scale).translate(tuple(center)), str(output / "reconstruction.step"))
    return len(shape.Solids())


def main():
    command = parser()
    command.add_argument("--method", choices=("cad-recode", "cadrille"), required=True)
    command.add_argument("--project", type=Path, required=True)
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--tokenizer", type=Path, required=True)
    args = command.parse_args()
    if args.method == "cad-recode":
        model_class = load_recode(args.project)
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), pad_token="<|im_end|>",
                                                  padding_side="left", local_files_only=True)
    else:
        model_class, collate = load_cadrille(args.project)
        processor = AutoProcessor.from_pretrained(str(args.tokenizer), min_pixels=256 * 28 * 28,
                                                  max_pixels=1280 * 28 * 28, padding_side="left",
                                                  local_files_only=True)
        tokenizer = processor.tokenizer
    model = model_class.from_pretrained(str(args.checkpoint), torch_dtype=torch.float16,
                                       attn_implementation="sdpa", local_files_only=True).eval().cuda()
    model.point_encoder.float()
    torch.set_default_dtype(torch.float32)

    @torch.no_grad()
    def predict(source, output):
        mesh, points, _ = sample_points(source, 8192)
        center = mesh.bounds.mean(axis=0)
        half_extent = float(mesh.extents.max()) / 2
        points = farthest_points((points - center) / half_extent, 256).astype(np.float32)
        if args.method == "cad-recode":
            prompt = [tokenizer.pad_token_id] * len(points) + [tokenizer("<|im_start|>").input_ids[0]]
            batch = dict(input_ids=torch.tensor([prompt]),
                         attention_mask=torch.tensor([[-1] * len(points) + [1]]),
                         point_cloud=torch.from_numpy(points[None]))
        else:
            prepared = collate([dict(point_cloud=points, description="Generate cadquery code",
                                     file_name=source.stem)], processor, n_points=len(points), eval=True)
            batch = {key: prepared[key] for key in
                     ("input_ids", "attention_mask", "point_clouds", "is_pc", "is_img")}
        generated = model.generate(**{key: value.cuda() for key, value in batch.items()},
                                   max_new_tokens=768, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        tail = generated[0, batch["input_ids"].shape[1]:]
        code = tokenizer.decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        if code.startswith("```"):
            code = "\n".join(code.splitlines()[1:]).split("```", 1)[0].strip()
        (output / "reconstruction.py").write_text(code + "\n")
        write_json(output / "transform.json", dict(source_center=center.tolist(),
                                                   program_to_world_scale=half_extent / 100))
        solids = export_code(code, output, center, half_extent / 100)
        return dict(samples=256, generated_tokens=len(tail), solids=solids, precision="float16",
                    attention="sdpa", checkpoint=str(args.checkpoint))

    run_cases(args, predict)


if __name__ == "__main__":
    main()
