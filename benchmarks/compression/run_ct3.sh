#!/usr/bin/env bash
set -euo pipefail

if (($# != 2)) || [[ -z "${PYTHON:-}" ]]; then
    printf 'Usage: PYTHON=/absolute/path/to/python bash %s ABSOLUTE_OUTPUT ABSOLUTE_ECG_DATA\n' "$0" >&2
    exit 2
fi
if [[ "$1" != /* || "$2" != /* || "$PYTHON" != /* ]]; then
    printf 'Output, ECG data and PYTHON paths must be absolute\n' >&2
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/src:$PWD"
export CT_IDENTITY
CT_IDENTITY=$(git rev-parse --verify 'HEAD^{commit}')
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
out=$(realpath -m -- "$1")
data=$2
if [[ "$out" == "$PWD" || "$out" == "$PWD/"* ]]; then
    printf 'Output must be outside the pinned worktree\n' >&2
    exit 2
fi
mkdir -p -- "$out"
exec 9>"$out/.driver.lock"
flock -n 9

lane() {
    local phase=$1 cpus=$2 family
    shift 2
    for family in "$@"; do
        printf 'CT-3 %s: %s\n' "$phase" "$family"
        nice -n 5 taskset -c "$cpus" "$PYTHON" -u -m benchmarks.compression.turnover_panel3 \
            "$phase" --family "$family" --out "$out" --data "$data" \
            >>"$out/$phase-$family.log" 2>&1 || return "$?"
    done
}

run_phase() {
    local phase=$1 first second status=0
    lane "$phase" 0,2,4 ecg henon &
    first=$!
    lane "$phase" 6,8,10 mackey_glass lorenz rossler &
    second=$!
    wait "$first" || status=$?
    wait "$second" || status=$?
    return "$status"
}

run_phase prepare
"$PYTHON" -u -m benchmarks.compression.turnover_panel3 freeze --out "$out"
run_phase evaluate
"$PYTHON" -u -m benchmarks.compression.turnover_panel3 summarize --out "$out"
