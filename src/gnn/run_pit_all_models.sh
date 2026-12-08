#!/usr/bin/env bash
set -u
FEATURES="${1:-v1}"
MODELS="${PIT_MODELS:-FastGraphSAGE FastGCN FastGAT RTGCN HybridLSTMGNN DiffGraphTransformer FinanceCost}"
export PIT_FEATURE_SET="$FEATURES"
export PIT_HPO_EVERY="${PIT_HPO_EVERY:-5}"
export PIT_HPO_HOURS="${PIT_HPO_HOURS:-1.0}"
export PIT_HPO_TRIALS="${PIT_HPO_TRIALS:-500}"
export PIT_RETRAIN_EVERY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SUFFIX="direction$([ "$FEATURES" = "v1" ] || echo "_f$FEATURES")"
mkdir -p executed_direction logs
notify() { python -m gnn_pipeline.notify "$1" > /dev/null 2>&1 || true; }
for M in $MODELS; do
  if [ -f "predictions/${M}_${SUFFIX}_pit_summary.json" ]; then
    echo "$(date '+%F %T') $M: already finished, skipped"; continue
  fi
  if [ "$M" = "FastGraphSAGE" ]; then export PIT_CONTROL=1; else export PIT_CONTROL=0; fi
  echo "$(date '+%F %T') $M: start (features $FEATURES, HPO every $PIT_HPO_EVERY y, ${PIT_HPO_HOURS} h per search)"
  notify "$M: start (features $FEATURES)"
  PIT_MODEL="$M" python -m jupyter nbconvert --to notebook --execute pit_walk_forward.ipynb \
      --output "executed_direction/pit_${M}_${FEATURES}.ipynb" \
      --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 > "logs/pit_${M}_${FEATURES}.log" 2>&1 \
    && { echo "$(date '+%F %T') $M: done"; notify "$M: done"; } \
    || { echo "$(date '+%F %T') $M: FAILED (see logs/pit_${M}_${FEATURES}.log)"; notify "$M: FAILED, see logs/pit_${M}_${FEATURES}.log"; }
done
echo "$(date '+%F %T') all models finished"
notify "all models finished"
