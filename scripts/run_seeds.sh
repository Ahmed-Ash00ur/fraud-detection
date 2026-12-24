#!/usr/bin/env bash
# Build one simulated world per seed and train every model on it: run_seeds.sh 42 1 2 3 4
# With SETS=tabular it trains only the model that is served, which needs no graph.
# Everything lands in data/seeds/<seed>. Finished steps are skipped, so a stopped run can go on.
# Delete data/seeds/<seed> after changing code or settings.
set -euo pipefail
PY=${PY:-python}
SETS=${SETS:-tabular reports graph hybrid}
export CUBLAS_WORKSPACE_CONFIG=:4096:8

for seed in "$@"; do
  dir=data/seeds/$seed
  raw=$dir/raw processed=$dir/processed registry=$dir/registry
  mkdir -p "$raw" "$processed" "$registry"
  [ -f "$raw/manifest.json" ] || $PY -m fraud_detection.simulator.runner --seed "$seed" --out "$raw"
  [ -f "$processed/features.parquet" ] ||
    $PY -m fraud_detection.features.offline_replay --raw "$raw" --out "$processed"
  [ "$SETS" = tabular ] || [ -f "$processed/graph.parquet" ] ||
    $PY -m fraud_detection.graph.structural --raw "$raw" --out "$processed"
  [ "$SETS" = tabular ] || [ -f "$processed/gnn.parquet" ] ||
    $PY -m fraud_detection.graph.train_sage --raw "$raw" --out "$processed" --registry "$registry"
  for set in $SETS; do
    [ -f "$registry/$set/metadata.json" ] ||
      $PY -m fraud_detection.models.train_lgbm --raw "$raw" --processed "$processed" \
        --registry "$registry" --features "$set" | tail -1
  done
done
