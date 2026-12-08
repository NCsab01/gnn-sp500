#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
[ -f ~/.telegram_env ] && source ~/.telegram_env
PY=${PY:-python}
export PIT_FEATURE_SET=v2 PIT_RUN_HPO=0 PIT_CONTROL=0
export PIT_GRAPH_MODE=${PIT_GRAPH_MODE:-corr}
mkdir -p logs executed_direction
for M in ${PIT_MODELS:-${PIT_MODEL:-FastGraphSAGE}}; do
  if [ "$M" = "FastGraphSAGE" ]; then HE=${PIT_HPO_EVERY:-1}; else HE=${PIT_HPO_EVERY:-5}; fi
  for S in ${SEEDS:-1 2 3 4 5}; do
    R="seed${S}"; [ "$PIT_GRAPH_MODE" != "corr" ] && R="${R}_g${PIT_GRAPH_MODE}"
    if [ "$S" = "42" ] && [ "$PIT_GRAPH_MODE" = "corr" ]; then echo "skip $M seed 42 corr (the original run)"; continue; fi
    echo "$(date '+%F %T') $M $R"
    $PY -m gnn_pipeline.notify "robustness run: $M v2 $R started"
    PIT_MODEL=$M PIT_HPO_EVERY=$HE PIT_SEED=$S $PY -m jupyter nbconvert --to notebook --execute pit_walk_forward.ipynb \
        --output executed_direction/pit_${M}_v2_${R}.ipynb \
        --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 > logs/pit_${M}_v2_${R}.log 2>&1
    status=$?
    if [ $status -ne 0 ]; then
      $PY -m gnn_pipeline.notify "robustness run $M $R FAILED (exit $status): $(tail -c 300 logs/pit_${M}_v2_${R}.log)"
    else
      $PY -m gnn_pipeline.notify "robustness run: $M v2 $R done"
    fi
  done
done
$PY -m gnn_pipeline.notify "run_pit_seeds.sh finished (${PIT_MODELS:-${PIT_MODEL:-FastGraphSAGE}}, seeds ${SEEDS:-1 2 3 4 5}, graph $PIT_GRAPH_MODE)"
