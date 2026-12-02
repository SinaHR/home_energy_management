#!/usr/bin/bash
# Run the pipeline on synthetic data from different seeds; collect every kpis.json in results.txt
set -u
cd "$(dirname "$0")"                      # project root

PY=.venv/bin/python
SEEDS=($(seq 2 20))
OUT_TXT=results_seed_sweep.txt
DATA_ROOT=data_seeds                      # per-seed inputs; data/ is not touched
RUN_ROOT=results/seed_sweep

: > "$OUT_TXT"                            # start with an empty results.txt

for s in "${SEEDS[@]}"; do
    echo "=== seed $s ==="
    "$PY" tools/make_example_data.py --out "$DATA_ROOT/seed_$s" --seed "$s" || { echo "generation failed for seed $s" >&2; continue; }

    "$PY" run_pipeline.py --data-dir "$DATA_ROOT/seed_$s" --out "$RUN_ROOT" --name "seed_$s" --quiet
    rc=$?

    echo "--- seed = $s ---" >> "$OUT_TXT"
    if [[ -f "$RUN_ROOT/seed_$s/kpis.json" ]]; then
        cat "$RUN_ROOT/seed_$s/kpis.json" >> "$OUT_TXT"
        echo >> "$OUT_TXT"
    else
        echo "(no kpis.json, run_pipeline exit code $rc)" >> "$OUT_TXT"
    fi
done

echo "Done: $OUT_TXT"
