# Joint bank and scalar feedback reproduction

The off-protocol study froze at
`5e7c0ee2a86e37002a52c0da5311c38694d32993` with benchmark identity
`722816f2433ab2fe9c5347d638cdaf72367580d5`. The two-worker CPU run
completed all four panels in 32m11s. The original checkpoints and
launch record remain in `.research-runs/joint/`.

[Execution record](run-record.md) · [Summary](summary.log) ·
[Compact report](compact_report.txt) · [Independent audit](independent-audit/audit.log)

## Restore the results

Run from the repository root. Use a fresh restore path. The archive
contains 202 seed checkpoints plus the run settings and completion
marker. Every archived member was checked byte for byte against the
original. The member manifest lists the individual SHA-256 values.

```bash
p=results/ml_gate/pilots/2026-12-21_rotated
archive="$PWD/$p/joint"
root="$PWD/.research-runs/joint/restored"
mkdir -p "$(dirname "$root")"
mkdir "$root"
(cd "$archive" && sha256sum -c artifact-sha256.txt)
tar -xzf "$archive/checkpoints.tar.gz" -C "$root"
(cd "$root" && sha256sum -c "$archive/checkpoint-sha256.txt")
```

## Verify and replay

Use the frozen pilot sources and the same environment as the archived
run. The commands below use an existing read-only Housing cache.
Both alias names are available to the loader. The raw cache hash was
`740b911884b5405599c461cf5c9a620aad36c63a0d32494567de2ebee803a42f`.
The loader disables downloads.

```bash
python="$PWD/../leenef/venv/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/$p" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SKLEARN_DATA="$PWD/../leenef/data/sklearn" SCIKIT_LEARN_DATA="$root/cache"
mkdir "$SCIKIT_LEARN_DATA"
for name in cal_housing.pkz cal_housing_py3.pkz; do
  ln -s "$SKLEARN_DATA/cal_housing_py3.pkz" "$SCIKIT_LEARN_DATA/$name"
done
ulimit -v 8000000
"$python" "$p/run_joint.py" --out "$root/frozen" --verify
"$python" "$p/run_joint.py" --out "$root/frozen" --summary
"$python" "$p/run_joint.py" --out "$root/frozen" --replay first 2834
"$python" "$p/run_joint.py" --out "$root/frozen" --replay repeat 2898
"$python" "$p/run_joint.py" --out "$root/frozen" --replay transfer 2962
"$python" "$p/run_joint.py" --out "$root/frozen" --replay housing 3026
```

The independent audit compares the archived input and proposal fingerprints,
rank and validation choices, code hashes, summaries and replay logs. It
can run on the restored checkpoints with the original logs alongside them.
The archived `compact_report.py` uses the original `.research-runs/joint/frozen`
checkpoint path.

```bash
mkdir "$root/independent-audit"
cp "$archive"/{frozen,verify,summary,replay-*}.log "$root/"
cp "$archive/independent-audit/audit.py" "$root/independent-audit/"
"$python" "$root/independent-audit/audit.py"
```

For a full rerun, use the frozen revision and the
[original launch protocol](../../../../../docs/multilayer_rotated_axes.md#joint-bank-and-scalar-feedback-off-protocol).
Give the rerun its own durable output path. Run model fits and verification
sequentially with the limits above.
