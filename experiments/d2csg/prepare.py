from pathlib import Path
from hashlib import sha256
import csv
import json
import os
import shutil
import subprocess

import h5py
import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get("D2CSG_RUN", str(ROOT / ".pytest_cache/d2csg_notebook"))).resolve()
UPSTREAM = (ROOT.parent / "csg/D2CSG").resolve()
SNAPSHOT = RUN / "code"
DATA = RUN / "data"

def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def audit_mesh(source_path, dataset, name):
    source = trimesh.load(str(source_path), force="mesh", process=False)
    case = dataset / "shapes" / name
    archived = trimesh.load(str(case / "model.obj"), force="mesh", process=False)
    assert np.array_equal(source.vertices, archived.vertices)
    assert np.array_equal(source.faces, archived.faces)
    center = source.bounds.mean(axis=0)
    scale = float(np.linalg.norm(source.extents))
    points = (source.vertices - center) / scale
    normalized = trimesh.load(str(case / "model_normalized.obj"), force="mesh", process=False)
    if points.shape == normalized.vertices.shape:
        assert np.allclose(points, normalized.vertices, atol=1e-7, rtol=0)
        assert np.array_equal(source.faces, normalized.faces)
    else:
        from scipy.spatial import cKDTree
        # Old preprocessing of 0014xxx removed duplicate/coincident vertices.
        assert cKDTree(points).query(normalized.vertices)[0].max() < 2e-7
        assert cKDTree(normalized.vertices).query(points)[0].max() < 2e-7
        # Both caches retain the original source mesh. The older batch may
        # also collapse degenerate or near-duplicate triangles when normalizing.
        assert np.allclose(normalized.bounds, np.stack((points.min(0), points.max(0))), atol=1e-7, rtol=0)
    return center.tolist(), scale


def copy_code():
    SNAPSHOT.mkdir(exist_ok=False)
    paths = [UPSTREAM / file for file in ("fine-tuning_dropout.py", "test.py", "quadric_to_basic.py")]
    for directory in ("networks", "utils"):
        paths.extend((UPSTREAM / directory).glob("*.py"))
    for asset in paths:
        output = SNAPSHOT / asset.relative_to(UPSTREAM)
        output.parent.mkdir(exist_ok=True)
        shutil.copy2(asset, output)
    mesh_path = SNAPSHOT / "utils/mesh_global.py"
    mesh = mesh_path.read_text()
    assert mesh.count("(overall_index.long() / N) % N") == 2
    assert mesh.count("((overall_index.long() / N) / N) % N") == 2
    mesh = mesh.replace("(overall_index.long() / N) % N", "(overall_index // N) % N")
    mesh = mesh.replace("((overall_index.long() / N) / N) % N", "overall_index // (N * N)")
    start = mesh.index("def create_mesh_dualcsg_mask")
    end = mesh.index("def create_mesh_csg_primi_compact_one_primi", start)
    func = mesh[start:end]
    func = func.replace("if samples is None:\n\t\tprint('samples none')",
                        "if samples is None or len(samples) == 0:\n\t\traise ValueError('phase-3 export found no occupied samples')")
    assert "if scad_flag:\n\t\tnumpy_file" in func
    func = func.replace("if scad_flag:\n\t\tnumpy_file", "if not primi_count:\n\t\tnumpy_file", 1)
    func = func.replace("left_ops = connection_t_convex.cpu().numpy(), right_ops = connection_t_concave.cpu().numpy())",
                        "left_ops = connection_t_convex.cpu().numpy(), right_ops = connection_t_concave.cpu().numpy(),\n\t\t         quadrics = original_plane[0], concave_level_set = concave_level_set)")
    start_empty = func.index("\t\tif concave_mesh_left is None:", func.index("\n\tif scad_flag:\n\t\treturn"))
    end_empty = func.index("\n\t\telse:", start_empty)
    func = func[:start_empty] + "\t\tif concave_mesh_left is None:\n\t\t\traise ValueError('phase-3 difference has no positive solid')" + func[end_empty:]
    mesh_path.write_text(mesh[:start] + func + mesh[end:])
    train_path = SNAPSHOT / "fine-tuning_dropout.py"
    train = train_path.read_text().replace("model_epoch, planes_code, generator.unused_convex = results",
                                           "model_epoch, loaded_code, generator.unused_convex = results").replace(
                                               "model_epoch, planes_code = results", "model_epoch, loaded_code = results")
    for indentation in ("\t\t\t\t", "\t\t\t\t\t"):
        line = "\n" + indentation + "print('planes_code loaded, ', planes_code.shape)"
        assert train.count(line) == 1
        train = train.replace(line, "\n" + indentation + "with torch.no_grad():\n" + indentation
                              + "\tplanes_code.copy_(loaded_code)" + line)
    train_path.write_text(train)
    export_path = SNAPSHOT / "test.py"
    export = export_path.read_text()
    key = "\targs = arg_parser.parse_args()"
    assert export.count(key) == 1
    export = export.replace(key, key + "\n\tnp.random.seed(0)\n\ttorch.manual_seed(0)")
    export_path.write_text(export)
    for output in SNAPSHOT.rglob("*.py"):
        compile(output.read_text(), str(output), "exec")
    return {str(output.relative_to(SNAPSHOT)): sha256(output.read_bytes()).hexdigest()
            for output in sorted(SNAPSHOT.rglob("*.py"))}


def prepare():
    version = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    cases = read_rows(ROOT / "experiments/cadrille/results.csv")
    ids = [r["id"] for r in cases]
    assert len(ids) == len(set(ids)) == 32
    assert set(ids) == {r["id"] for r in read_rows(ROOT / "experiments/cadfit/notebook_results.csv")}
    assert set(ids) == {r["id"] for r in read_rows(ROOT / "experiments/our_auto_quality/ours_notebook_quality_report.csv")} - {"00003194"}
    cache = {}
    for group in ("abc_selected", "abc_selected_1"):
        dataset = UPSTREAM / "data_processing" / group
        with np.load(str(dataset / "test_names.npz")) as table, h5py.File(str(dataset / "ae_test.hdf5"), "r") as source:
            names = table["test_names"]
            assert len(names) == len(set(names)) == source["voxels"].shape[0] == source["points_64"].shape[0]
            if "names" in table:
                assert np.array_equal(names, table["names"])
            for i, name in enumerate(names):
                if str(name).startswith("file_"):
                    assert name not in cache
                    cache[name] = (dataset, i)
    pilot = os.environ.get("D2CSG_PILOT")
    if pilot:
        cases = [r for r in cases if r["id"] == pilot]
        assert len(cases) == 1
        ids = [pilot]
    RUN.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(exist_ok=False)
    manifest = []
    with h5py.File(str(DATA / "ae_test.hdf5"), "w") as output:
        voxels = output.create_dataset("voxels", (len(ids), 64, 64, 64, 1), dtype="uint8", compression="gzip")
        points = output.create_dataset("points_64", (len(ids), 24576, 4), dtype="float32", compression="gzip")
        for new_index, row in enumerate(cases):
            name = "file_" + row["id"]
            source_path = ROOT / "example_data/selected" / Path(row["source"]).name
            dataset, old_index = cache[name]
            center, scale = audit_mesh(source_path, dataset, name)
            with h5py.File(str(dataset / "ae_test.hdf5"), "r") as source:
                xyz = source["points_64"][old_index]
                values = source["values_64"][old_index]
                assert xyz.shape == (24576, 3) and values.shape == (24576, 1)
                assert set(np.unique(values)) == {0, 1}
                points[new_index, :, :3] = (xyz.astype(np.float32) + 0.5) / 256 - 0.5
                points[new_index, :, 3:] = values
                voxels[new_index] = source["voxels"][old_index]
            checkpoint = UPSTREAM / "quick_test" / "ModelParameters" / name / "best_stage3_64.pth"
            assert checkpoint.is_file() and checkpoint.stat().st_size
            manifest.append(dict(id=row["id"], name=name, source=str(source_path),
                                 notebook_group=row["notebook_group"], source_sha256=sha256(source_path.read_bytes()).hexdigest(),
                                 center=center, scale=scale, cached_dataset=str(dataset), cached_row=old_index,
                                 checkpoint=str(checkpoint), index=new_index))
            print(row["id"], "source geometry and HDF5 row verified", flush=True)
    np.savez(str(DATA / "test_names.npz"), test_names=[item["name"] for item in manifest])
    specs = json.loads((UPSTREAM / "quick_test/specs.json").read_text())
    specs["DataSource"] = str(DATA)
    (RUN / "specs.json").write_text(json.dumps(specs, indent=2) + "\n")
    (RUN / "manifest.json").write_text(json.dumps(dict(commit=version, samples=manifest, code_sha256=copy_code()),
                                                  indent=2) + "\n")


if __name__ == "__main__":
    prepare()
