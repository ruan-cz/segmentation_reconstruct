"""Reproducible no-GT point-cloud audit; run with python -m primitive_fitting.verify_fitting."""

import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from primitive_fitting.fitting import PrimitiveFitting, estimate_point_normals


KINDS = ('plane', 'cylinder', 'sphere', 'cone', 'torus', 'extrusion')
METHODS = dict(zip(KINDS, ('fit_planar', 'fit_cylinder', 'fit_sphere',
                          'fit_cone', 'fit_torus', 'fit_extrusion_direction')))
DOF = dict(plane=3, sphere=4, cylinder=5, cone=6, torus=7)


def residuals(kind, points, params, normals):
    """Distances to the infinite supporting surface, and unoriented normals."""
    if kind == 'extrusion':
        return None, np.abs(normals @ params)
    if kind == 'plane':
        return np.abs(points @ params[:3] + params[3]), np.tile(params[:3], (len(points), 1))
    q = points - params[:3]
    if kind == 'sphere':
        return np.abs(np.linalg.norm(q, axis=1) - params[3]), q
    axis = params[3:6]
    z = q @ axis
    radial = q - np.outer(z, axis)
    rho = np.linalg.norm(radial, axis=1)
    unit = radial / np.maximum(rho[:, None], np.finfo(float).tiny)
    if kind == 'cylinder':
        return np.abs(rho - params[6]), radial
    if kind == 'cone':
        theta = params[6]
        along_ray = rho * np.sin(theta) + z * np.cos(theta)
        distances = np.abs(rho * np.cos(theta) - z * np.sin(theta))
        distances[along_ray < 0] = np.linalg.norm(q[along_ray < 0], axis=1)
        return distances, unit * np.cos(theta) - axis * np.sin(theta)
    return np.abs(np.hypot(rho - params[6], z) - params[7]), q - unit * params[6]


def measure(kind, points, params, normals, train_ids):
    scale = np.linalg.norm(np.ptp(points, axis=0))
    distances, predicted = residuals(kind, points, params, normals)
    if kind == 'extrusion':
        return {'normal_inlier_rate': float(np.mean(predicted <= .05)),
                'normal_orthogonality_rms': float(np.sqrt(np.mean(predicted ** 2)))}
    length = np.linalg.norm(predicted, axis=1)
    alignment = np.abs(np.sum(predicted * normals, axis=1)) / np.maximum(length, 1e-30)
    angle = 10 if kind == 'plane' else 20
    normal_ok = (length > 0) & (alignment >= np.cos(np.deg2rad(angle)))
    heldout = np.ones(len(points), dtype=bool)
    heldout[train_ids] = False
    if not heldout.any():
        heldout[:] = True
    result = {
        'rms_relative': float(np.sqrt(np.mean(distances ** 2)) / scale),
        'p95_relative': float(np.percentile(distances, 95) / scale),
        'geometry_inlier_rate': float(np.mean(distances <= .01 * scale)),
        'heldout_rms_relative': float(np.sqrt(np.mean(distances[heldout] ** 2)) / scale),
        'heldout_inlier_rate': float(np.mean(distances[heldout] <= .01 * scale)),
        'normal_inlier_rate': float(np.mean(normal_ok)),
    }
    return result


def render(rows, input_dir, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for page in range((len(rows) + 24) // 25):
        fig = plt.figure(figsize=(15, 15))
        for i, row in enumerate(rows[page * 25:(page + 1) * 25]):
            points = np.loadtxt(input_dir / (row['model'] + '.txt'), delimiter=',')
            name = row['best_geometric_candidate']
            if name:
                errors, _ = residuals(name, points, np.asarray(row['after'][name]['params']),
                                     np.zeros_like(points))
                color = errors / np.linalg.norm(np.ptp(points, axis=0))
                rms = row['after'][name]['rms_relative']
            else:
                color, rms = np.zeros(len(points)), float('nan')
            p = points - points.mean(axis=0)
            _, _, axes = np.linalg.svd(p, full_matrices=False)
            p = p @ axes.T
            take = np.linspace(0, len(p) - 1, min(1000, len(p)), dtype=int)
            ax = fig.add_subplot(5, 5, i + 1, projection='3d')
            ax.scatter(*p[take].T, s=1, c=color[take], cmap='turbo', vmin=0, vmax=.03)
            span = np.ptp(p, axis=0).max() / 2
            mid = (p.max(axis=0) + p.min(axis=0)) / 2
            ax.set(xlim=(mid[0]-span, mid[0]+span), ylim=(mid[1]-span, mid[1]+span),
                   zlim=(mid[2]-span, mid[2]+span))
            ax.set_title(f"{row['model']}: {name or 'unknown'}\nRMS/diag={rms:.4f}", fontsize=8)
            ax.set_axis_off()
            ax.view_init(25, 40)
        fig.tight_layout()
        fig.savefig(output_dir / f'residuals_{page+1}.png', dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('example_data/fitting_test/pointCloud'))
    parser.add_argument('--output', type=Path, default=Path('example_results/fitting_test'))
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--before-geometry', type=Path,
                        help='Snapshot of geometry_primitive.py; use identical samples/normals for before/after')
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    before = {}
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        if isinstance(previous, dict):
            before = {row['model']: row['before'] for row in previous['models']}
        else:
            before = {row['model']: row['fits'] for row in previous}
    old_geometry = None
    if args.before_geometry:
        spec = importlib.util.spec_from_file_location('primitive_fitting_before', args.before_geometry)
        old_geometry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_geometry)
    files = sorted(args.input.glob('*.txt'), key=lambda p: int(p.stem.replace('pointCloud', '')))
    if not files:
        raise ValueError(f'No point clouds in {args.input}')
    rows = []
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        for path in files:
            points = np.loadtxt(path, delimiter=',', ndmin=2)
            normals = estimate_point_normals(points)
            take = np.sort(np.random.default_rng(0).choice(len(points), min(256, len(points)), replace=False))
            fitter = PrimitiveFitting(points[take], v_normal=normals[take])
            row = {'model': path.stem, 'points': len(points), 'train_points': len(take),
                   'before': before.get(path.stem, {}), 'after': {}}
            if old_geometry is not None:
                p, n = points[take], normals[take]
                faces = np.empty((0, 3), dtype=int)
                empty, areas = np.empty((0, 3)), np.empty(0)
                g = old_geometry
                old_fitters = {
                    'plane': g.Plane(p, faces, empty, areas, empty),
                    'cylinder': g.Cylinder(p, faces, empty, empty, areas, n),
                    'sphere': g.Sphere(p, faces, empty, areas, empty, n),
                    'cone': g.Cone(p, faces, empty, empty, n),
                    'torus': g.Torus(p), 'extrusion': g.Extrusion(p, faces, empty, n),
                }
                for kind, model in old_fitters.items():
                    begin = time.perf_counter()
                    try:
                        rate, params = model.fit(np.arange(len(take)), True)
                        row['before'][kind] = {'rate': float(rate), 'params': params.tolist(),
                                               'seconds': time.perf_counter() - begin}
                    except Exception as error:
                        row['before'][kind] = {'error': repr(error), 'seconds': time.perf_counter() - begin}
            for kind in KINDS:
                begin = time.perf_counter()
                try:
                    rate, params = getattr(fitter, METHODS[kind])(np.arange(len(take)), is_v_id=True)
                    assert np.isfinite(rate) and 0 <= rate <= 1
                    fit = {'rate': float(rate), 'params': params.tolist(),
                           'valid_parameters': bool(np.isfinite(params).all()),
                           'seconds': time.perf_counter() - begin}
                    if np.isfinite(params).all():
                        fit.update(measure(kind, points, params, normals, take))
                except Exception as error:
                    fit = {'error': repr(error), 'seconds': time.perf_counter() - begin}
                row['after'][kind] = fit
                old = row['before'].get(kind, {})
                if old.get('params') and np.isfinite(np.asarray(old['params'], dtype=float)).all():
                    old.update(measure(kind, points, np.asarray(old['params'], dtype=float), normals, take))
            viable = [(name, fit) for name, fit in row['after'].items()
                      if name != 'extrusion' and 'rms_relative' in fit]
            # Complexity-penalized residual is only a tentative ranking, never GT.
            name = min(viable, key=lambda item: len(points) * np.log(max(item[1]['rms_relative']**2, 1e-20))
                       + DOF[item[0]] * np.log(len(points)))[0] if viable else None
            row['best_geometric_candidate'] = name
            row['accepted_candidate'] = name if name and (
                row['after'][name]['heldout_inlier_rate'] >= .9
                and row['after'][name]['normal_inlier_rate'] >= .9) else None
            rows.append(row)
            if len(rows) % 10 == 0:
                print('Audited', len(rows), flush=True)
    elapsed = time.perf_counter() - start
    summary = {'models': len(rows), 'seconds': elapsed, 'has_ground_truth': False,
               'normal_source': 'unoriented multiscale PCA (24/48/96 neighbors) on full input',
               'optimization_points': 'fixed seed=0, at most 256 per cloud; score all held-out points',
               'exceptions': sum('error' in f for r in rows for f in r['after'].values()),
               'accepted_candidates': sum(r['accepted_candidate'] is not None for r in rows)}
    summary['fitting_seconds'] = {stage: sum(f.get('seconds', 0) for row in rows for f in row[stage].values())
                                  for stage in ('before', 'after')}
    args.output.mkdir(parents=True, exist_ok=True)
    def json_safe(value):
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [json_safe(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    (args.output / 'fitting_report.json').write_text(json.dumps(json_safe({'summary': summary, 'models': rows}),
                                                              indent=2, allow_nan=False), encoding='utf-8')
    if args.render:
        render(rows, args.input, args.output)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
