#!/usr/bin/env bash
set -euo pipefail

: "${PYTHON:?Set PYTHON to the project's virtualenv interpreter}"
: "${THREADS:?Set THREADS to the pinned run's CPU thread count}"
out=${1:?Pass a result directory}
mkdir -p "$out"

export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
for dataset in FashionMNIST CIFAR10; do
    "$PYTHON" -u -m benchmarks.neuron_selection.pool_prune_panel calibrate \
        --dataset "$dataset" --threads "$THREADS" --out "$out/calibration_$dataset.json"
done
for dataset in FashionMNIST CIFAR10; do
    "$PYTHON" -u -m benchmarks.neuron_selection.pool_prune_panel run \
        --dataset "$dataset" --threads "$THREADS" --calibration "$out/calibration_$dataset.json" \
        --out "$out/evaluation_$dataset.json"
done
"$PYTHON" -u -m benchmarks.neuron_selection.analyze_pool_prune \
    --fashion "$out/evaluation_FashionMNIST.json" "$out/calibration_FashionMNIST.json" \
    --cifar "$out/evaluation_CIFAR10.json" "$out/calibration_CIFAR10.json" \
    --out "$out/summary.json"
