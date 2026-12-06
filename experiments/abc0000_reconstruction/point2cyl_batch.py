"""Batch the existing Point2Cyl + IGR union adapter in the Point2Cyl runtime."""

import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
from time import perf_counter
import traceback

import torch


def load_adapter(path):
    spec = importlib.util.spec_from_file_location("point2cyl_adapter", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_axis(normals, barrel, base, _labels, _bases):
    """Weight the rows directly, equivalent to multiplying by diag(weights)."""
    normals = normals.unsqueeze(1)
    b = barrel.transpose(1, 2).unsqueeze(-1) * normals
    c = base.transpose(1, 2).unsqueeze(-1) * normals
    matrices = b.transpose(-1, -2) @ b - c.transpose(-1, -2) @ c
    return torch.linalg.eigh(matrices, UPLO="U")[1][..., 0]


def verify_axis_fit(adapter):
    torch.manual_seed(31)
    normals = torch.randn(1, 256, 3, device="cuda")
    weights = torch.rand(1, 256, 16, device="cuda").softmax(-1)
    params = (normals, weights[..., ::2], weights[..., 1::2], None, None)
    old = adapter.estimate_extrusion_axis(*params)
    new = fit_axis(*params)
    dot = (old * new).sum(dim=-1).abs()
    if not torch.allclose(dot, torch.ones_like(dot), atol=1e-5, rtol=0):
        raise RuntimeError("Batched axis fit disagrees with Point2Cyl axis fit")


def timeout_handler(_signal, _frame):
    raise TimeoutError("per-case time budget exceeded")


def run_case(item, adapter, models, base, timeout):
    output = base / item["id"]
    output.mkdir(exist_ok=True)
    report_path = output / "report.json"
    if report_path.is_file():
        return
    started = perf_counter()
    signal.alarm(timeout)
    try:
        with tempfile.TemporaryDirectory(dir=str(output)) as directory:
            geometry = Path(directory) / "geometry"
            with (output / "run.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                adapter.reconstruct(Path(item["source"]), geometry, *models, 128)
            info = json.loads((geometry / "reconstruction.json").read_text())
            for filename in ("reconstruction.obj", "profiles.npz", "reconstruction.json"):
                (geometry / filename).replace(output / filename)
        (output / "run.log").unlink()
        result = dict(status="ok", primitives=len(info["extrusions"]))
    except Exception as error:
        result = dict(status="timeout" if isinstance(error, TimeoutError) else "failed",
                      error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(limit=7))
    finally:
        signal.alarm(0)
    temp = report_path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(id=item["id"], seconds=perf_counter() - started, **result)) + "\n")
    temp.replace(report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())["samples"]
    cases = cases[:args.limit] if args.limit else cases
    cases = cases[args.worker::args.workers]
    signal.signal(signal.SIGALRM, timeout_handler)
    adapter = load_adapter(args.adapter)
    verify_axis_fit(adapter)
    adapter.estimate_extrusion_axis = fit_axis
    model = adapter.backbone(output_sizes=[3, 16]).cuda().eval()
    model.load_state_dict(torch.load("results/Point2Cyl/model.pth", map_location="cpu")["model"])
    encoder = adapter.PointNetEncoder(256, 2, with_normals=True).cuda().eval()
    decoder = adapter.ImplicitNet(258, [512] * 8, skip_in=[4], beta=100).cuda().eval()
    weights = torch.load("results/IGR_dense/latest.pth", map_location="cpu")
    encoder.load_state_dict(weights["encoder_state_dict"])
    decoder.load_state_dict(weights["model_state_dict"])
    base = args.raw / "point2cyl"
    base.mkdir(parents=True, exist_ok=True)
    print(f"Point2Cyl worker {args.worker}: {len(cases)} cases, {torch.cuda.get_device_name()}", flush=True)
    for index, item in enumerate(cases, 1):
        run_case(item, adapter, (model, encoder, decoder), base, args.timeout)
        if index % 20 == 0 or index == len(cases):
            print(f"Point2Cyl worker {args.worker}: {index}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
