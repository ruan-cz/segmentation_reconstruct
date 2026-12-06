#!/usr/bin/env bash
set -euo pipefail

repo=/home/ruancz/project/segmentation_reconstruct
point2cyl=/home/ruancz/project/csg/point2cyl
reports=$repo/experiments/abc0000_reconstruction
raw=/home/ruancz/project/csg/abc0000_pair_20261130
python=/home/ruancz/package/miniconda3/envs/py39/bin/python
phase=$1
score_stage=scores

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/segmentation-reconstruct-mpl
export PYTHONPATH=/tmp/d2csg-smoke.QA2GPs
mkdir -p "$raw"
exec 9>"$raw/$phase.lock"
flock -n 9

cpu() {
    cd "$repo"
    "$python" -Bu -m experiments.abc0000_reconstruction.benchmark run \
        --stage "$1" --workers "$2" --limit "$limit" --manifest "$reports/manifest.json" --raw "$raw"
}

gpu() {
    cd "$point2cyl"
    CUDA_VISIBLE_DEVICES=$1 .venv/bin/python -Bu "$reports/point2cyl_batch.py" \
        --worker "$2" --workers "$3" --manifest "$reports/manifest.json" --raw "$raw" \
        --limit "$limit" --adapter "$point2cyl/reconstruction_repo_mesh_20261129/reconstruct.py"
}

if [[ "$phase" == fixed ]]; then
    limit=0
    score_stage=scores_fixed
    cpu scores_fixed 28 > "$raw/fixed-scores.log" 2>&1
elif [[ "$phase" == pilot ]]; then
    limit=8
    cpu ours 8 > "$raw/pilot-ours.log" 2>&1 &
    ours=$!
    gpu 1 0 1 > "$raw/pilot-point2cyl.log" 2>&1 &
    point=$!
    wait "$ours"
    wait "$point"
    cpu scores 8 > "$raw/pilot-scores.log" 2>&1
elif [[ "$phase" == full ]]; then
    limit=0
    cpu ours 28 > "$raw/full-ours.log" 2>&1 &
    ours=$!
    gpu 1 0 3 > "$raw/full-point2cyl-0.log" 2>&1 &
    p0=$!
    gpu 3 1 3 > "$raw/full-point2cyl-1.log" 2>&1 &
    p1=$!
    gpu 2 2 3 > "$raw/full-point2cyl-2.log" 2>&1 &
    p2=$!
    while kill -0 "$ours" 2>/dev/null || kill -0 "$p0" 2>/dev/null ||
          kill -0 "$p1" 2>/dev/null || kill -0 "$p2" 2>/dev/null; do
        cpu scores 12 >> "$raw/full-scores.log" 2>&1
        sleep 20
    done
    for pid in "$ours" "$p0" "$p1" "$p2"; do
        if ! wait "$pid"; then
            echo "Reconstruction worker $pid failed. See the corresponding full log." >&2
        fi
    done
    cpu scores 20 >> "$raw/full-scores.log" 2>&1
else
    echo "expected pilot, full or fixed" >&2
    exit 2
fi
cd "$repo"
"$python" -Bu -m experiments.abc0000_reconstruction.summarize --raw "$raw" \
    --manifest "$reports/manifest.json" --limit "$limit" --output "$reports/$phase" \
    --score-stage "$score_stage"
