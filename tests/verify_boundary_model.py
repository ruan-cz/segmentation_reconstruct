"""Read-only real-model replay/GT evaluation; optional disposable VSA snapshot.

Run from the repository root with py39 and -B. No notebook or result is written.
GT is used by this diagnostic only, never by the segmentation implementation.
"""
import argparse
import ast
import json
from pathlib import Path
import sys
import time

import openmesh  # Load before igl on the project's Windows py39 runtime.
import igl
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from patch_graph.patch_mesh import PatchMesh, BorderType
from patch_segment import boundary_optimization as optimization
from patch_segment.core import pre_split
from cutting.hierarchical import mesh_segment
from primitive_fitting.parameters import named_parameters


def notebook_config():
    values = {}
    notebook = json.loads((ROOT/'mesh_segmentation.ipynb').read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(line for line in cell['source']
                         if not line.lstrip().startswith(('%', '!')))
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    values[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return values


def source_faces(pm, v, f):
    """Containment on an original triangle, rather than unchecked nearest IDs."""
    a = v[f[:, 0]]
    u, w = v[f[:, 1]]-a, v[f[:, 2]]-a
    normal = np.cross(u, w)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    d00, d01, d11 = (u*u).sum(1), (u*w).sum(1), (w*w).sum(1)
    denominator = d00*d11-d01*d01
    tree = cKDTree(v[f].mean(1))
    result, worst = [], 0.
    scale = np.linalg.norm(np.ptp(v, axis=0))
    for start in range(0, len(pm.f), 1000):
        points = pm.f_center[start:start+1000]
        _, ids = tree.query(points, k=min(64, len(f)))
        q = points[:, None, :]-a[ids]
        x, y = (q*u[ids]).sum(2), (q*w[ids]).sum(2)
        b = (d11[ids]*x-d01[ids]*y)/denominator[ids]
        c = (d00[ids]*y-d01[ids]*x)/denominator[ids]
        # Dimensionless plane distance plus violation of barycentric bounds.
        score = abs((q*normal[ids]).sum(2))/scale + np.maximum.reduce(
            [-b, -c, b+c-1, np.zeros_like(b)])
        choice = score.argmin(1)
        worst = max(worst, float(score[np.arange(len(choice)), choice].max()))
        result.extend(ids[np.arange(len(choice)), choice])
    if worst >= 1e-8:
        raise ValueError(f'Source-face containment not established: {worst}')
    return np.asarray(result), worst


def quality(pm, truth):
    error = 0.
    for ids in pm.patch2f.values():
        weight = np.bincount(truth[ids], weights=pm.f_area[ids])
        error += weight.sum()-weight.max()
    predicted, target, aligned = 0., 0., 0.
    for edge, owners in pm._edge_faces.items():
        if len(owners) != 2:
            continue
        a, b = owners
        length = np.linalg.norm(pm.v[edge[0]]-pm.v[edge[1]])
        pred, gt = pm.f2patch[a] != pm.f2patch[b], truth[a] != truth[b]
        predicted += length*pred
        target += length*gt
        aligned += length*(pred and gt)
    return dict(majority_area_error=error/pm.f_area.sum(),
                boundary_precision=aligned/predicted if predicted else float(target == 0),
                boundary_recall=aligned/target if target else float(predicted == 0))


def evaluate(bt, allowed, truth, **kwargs):
    pm = bt.patch_mesh
    v, f, initial = pm.v.copy(), pm.f.copy(), pm.f2patch.copy()
    before = quality(pm, truth)
    stats = optimization.optimize_boundaries(bt, allowed, **kwargs)
    np.testing.assert_array_equal(pm.v, v)
    np.testing.assert_array_equal(pm.f, f)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(pm.patch2f.values()))), np.arange(len(f)))
    changes = {}
    for old, new in zip(initial, pm.f2patch):
        if old != new:
            key = f'{old}->{new}'
            changes[key] = changes.get(key, 0)+1
    report = dict(before=before, after=quality(pm, truth), stats=stats, changes=changes)
    print('BOUNDARY_GT', json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, help='Save pre-optimization arrays/models to a new disposable .npz')
    parser.add_argument('--snapshot', type=Path, help='Evaluate an existing local diagnostic snapshot without recutting')
    parser.add_argument('--answers', default='0,1', help='Recorded line/reference selections, default line0,surface1 (no continue answer)')
    args = parser.parse_args()
    if args.snapshot:
        with np.load(args.snapshot, allow_pickle=False) as data:
            models = json.loads(str(data['models']))
            labels = data['labels']
            pm = PatchMesh(data['v'], data['f'], {int(p): np.flatnonzero(labels == int(p)).tolist() for p in models})
            for p, node in pm.graph.nodes(data=True):
                model = models[str(p)]
                params = (named_parameters(model['type'], model['params'])
                          if isinstance(model['params'], dict) else np.asarray(model['params']))
                node.update(type=model['type'], params=params,
                            fitted_version=node['version'])
            bt = BorderType(pm, visualize=False, verbose=False)
            evaluate(bt, data['allowed'], data['truth'])
        return

    config = notebook_config()
    path = ROOT/config['obj_path']
    v, f = igl.read_triangle_mesh(str(path))
    gt_v, gt_f = igl.read_triangle_mesh(str(ROOT/'example_data/final/ply'/path.stem/'gt.ply'))
    np.testing.assert_array_equal(v, gt_v)
    np.testing.assert_array_equal(f, gt_f)
    truth = np.loadtxt(ROOT/'example_data/final/selected'/f'{path.stem}_gt.seg', dtype=int)
    assert len(truth) == len(f)
    optimize = optimization.optimize_boundaries
    reports = []
    def record(bt, allowed):
        pm = bt.patch_mesh
        source, error = source_faces(pm, v, f)
        if args.capture:
            models = {p: dict(type=n['type'], params=(n['params'].as_dict()
                      if hasattr(n['params'], 'as_dict') else n['params'].tolist()))
                      for p, n in pm.graph.nodes(data=True)}
            # Exclusive create avoids replacing any pre-existing local file.
            with args.capture.open('xb') as stream:
                np.savez_compressed(stream, v=pm.v, f=pm.f, labels=pm.f2patch,
                                    allowed=np.asarray(allowed), models=json.dumps(models), truth=truth[source])
            print('SNAPSHOT', str(args.capture), flush=True)
        # evaluate calls the original, rather than re-entering this wrapper.
        optimization.optimize_boundaries = optimize
        try:
            report = evaluate(bt, allowed, truth[source])
        finally:
            optimization.optimize_boundaries = record
        report['mapping_error'] = error
        reports.append(report)
        return report['stats']
    optimization.optimize_boundaries = record
    np.random.seed(13)
    start = time.perf_counter()
    patches, _, _ = pre_split(v, f, use_vsa=False, visualize=False, verbose=False)
    answers = iter(args.answers.split(','))
    v0, f0 = v.copy(), f.copy()
    try:
        objects = mesh_segment(v, f, patch2f=patches, visualize=False, verbose=False,
                               visualize_selection=False, visualize_vsa=False,
                               input_fn=lambda _: next(answers),
                               vsa_max_proxies=config['VSA_MAX_PROXIES'], vsa_max_iters=config['VSA_MAX_ITERS'])
    finally:
        optimization.optimize_boundaries = optimize
    np.testing.assert_array_equal(v, v0)
    np.testing.assert_array_equal(f, f0)
    for obj in objects:
        patches = obj['patch'].values() if isinstance(obj['patch'], dict) else obj['patch']
        np.testing.assert_array_equal(np.sort(np.concatenate(list(patches))), np.arange(len(obj['f'])))
    print('FINAL_REPLAY', json.dumps(dict(seconds=time.perf_counter()-start,
          parts=[(len(o['v']), len(o['f']), len(o['patch'])) for o in objects], diagnostics=reports)), flush=True)


if __name__ == '__main__':
    main()
