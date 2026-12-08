#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
[ -f ~/.telegram_env ] && source ~/.telegram_env
PY=${PY:-python}
export OLLAMA_BASE_URL=${OLLAMA_BASE_URL:-http://127.0.0.1:11500}
export OLLAMA_MODEL=${OLLAMA_MODEL:-qwen2.5:14b}
export OLLAMA_TEMPERATURE=${OLLAMA_TEMPERATURE:-0.2}
export OLLAMA_REPEAT_PENALTY=${OLLAMA_REPEAT_PENALTY:-1.25}
PRED=${PRED:-FastGraphSAGE}
mkdir -p logs executed_direction
for A in ${AGENTS:-03 02}; do
  if [ "$A" = "02" ]; then NB=agent_02_llm_multiagent.ipynb; else NB=agent_03_hybrid.ipynb; fi
  RUN="${OLLAMA_MODEL//[:\/]/-}_${PRED}_pit_next_open_weekly${RUN_SUFFIX:-}"
  export AGENT${A}_UNIVERSE=pit AGENT${A}_PREDICTOR=$PRED AGENT${A}_EXECUTION=next_open AGENT${A}_REBALANCE=weekly AGENT${A}_RUN=$RUN
  echo "$(date '+%F %T') agent_$A $RUN"
  $PY -m jupyter nbconvert --to notebook --execute $NB --output executed_direction/agent${A}_${RUN}.ipynb \
      --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 > logs/agent${A}_${RUN}.log 2>&1
  status=$?
  if [ $status -ne 0 ]; then
    $PY -m gnn_pipeline.notify "agent_$A $RUN FAILED (exit $status), see logs/agent${A}_${RUN}.log: $(tail -c 300 logs/agent${A}_${RUN}.log)"
  fi
done
$PY -m gnn_pipeline.notify "run_pit_agents.sh finished (${AGENTS:-03 02})"
