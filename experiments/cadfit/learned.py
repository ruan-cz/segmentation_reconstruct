"""Run only the frozen Notebook cohort with CADFit's official loop filter."""
import os
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "csg/CADFit"
CACHE = SOURCE.resolve() / "learned_runtime"
PROJECT = ROOT / ".pytest_cache/cadfit_learned/pipeline"
OUTPUT = ROOT / "experiments/cadfit/learned"
TORCH_PY = "/pub/data/ruancz/.notebook-baselines-20261130/cad-python/bin/python"


def prepare():
    PROJECT.mkdir(exist_ok=True)
    for path in SOURCE.glob("*.py"):
        shutil.copy2(path, PROJECT / path.name)
    path = PROJECT / "run_pipeline.py"
    text = path.read_text()
    start = text.index("        try:\n            from filter_loops import filter_jsons_inplace")
    end = text.index("    # Step 5:", start)
    # Upstream silently falls back to geometry on classifier exceptions.
    text = text[:start] + """        from filter_loops import filter_jsons_inplace
        filter_jsons_inplace(stl_path, [p for p in (loops_split_path, loops_split_revolve_path)
                                       if os.path.exists(p)])

""" + text[end:]
    path.write_text(text)
    original = (SOURCE / "filter_loops.py").read_text()
    local = original.replace('torch.hub.load("facebookresearch/dinov2", dino_name, trust_repo=True)',
                             f'torch.hub.load({str(CACHE / "dinov2-main")!r}, dino_name, source="local")')
    if local == original:
        raise RuntimeError("Unexpected upstream model loader")
    (PROJECT / "classifier.py").write_text(local)
    (PROJECT / "filter_loops.py").write_text(f'''
import os
import subprocess
from pathlib import Path

def filter_jsons_inplace(stl, paths):
    log = Path(os.environ["CADFIT_FILTER_LOG"])
    with log.open("w") as out:
        subprocess.run([{TORCH_PY!r}, "-Bu", {str(PROJECT / 'classifier.py')!r},
                        "--stl", stl, "--json", *paths, "--batch-size", "16",
                        "--model", {str(CACHE / 'model_mlp_med.pt')!r},
                        "--norm", {str(CACHE / 'normalization.npz')!r}],
                       env=dict(os.environ, PYTHONPATH={str(CACHE / 'render')!r}),
                       stdout=out, stderr=subprocess.STDOUT, check=True)
    if "scored " not in log.read_text():
        raise RuntimeError("No loop scores")
    with log.open("a") as out:
        print("FILTER_COMPLETED", file=out)
''')


if __name__ == "__main__":
    os.chdir(ROOT)
    prepare()
    OUTPUT.mkdir(exist_ok=True)
    os.environ.update(TORCH_HOME=str(CACHE / "torch"), OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      LD_LIBRARY_PATH="/home/ruancz/package/miniconda3/pkgs/xorg-libxrender-0.9.10-h7f98852_1003/lib:" + os.getenv("LD_LIBRARY_PATH", ""))
    jobs = []
    for i in range(5):
        with (OUTPUT / f"worker-{i}.log").open("a") as log:
            jobs.append(subprocess.Popen([SOURCE / ".venv/bin/python", "-Bu", "-m",
                "experiments.notebook_baselines.cadfit", "--learned", "--project", PROJECT,
                "--output", OUTPUT / "notebook", "--inner-workers", "12", "--timeout", "3600",
                "--workers", "5", "--worker", str(i)], stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % 4))))
    codes = [job.wait() for job in jobs]
    from batch import collect
    samples = json.loads((ROOT / "experiments/point2cyl/test/manifest.json").read_text())["samples"]
    summary = collect(OUTPUT, "notebook", samples, None, True, set())
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(int(any(codes)))
