#!/usr/bin/env bash
set -uo pipefail

cd "/home/data_extra/mimic_eicu/mimic eicu/medFactorgen"

LOG="logs/table15_readmission_sequence_llm_semantic_compact_allitems8192_labelonly_sft300.log"
OUT="results/table15_readmission_sequence_llm_semantic_compact_allitems8192_labelonly_sft300"

echo "[queue] started $(date -Is)"
while true; do
  GPU="$(
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F, '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2 + 0 < 2000) {print $1; exit}}'
  )"
  if [[ -n "${GPU}" ]]; then
    echo "[queue] launching on GPU ${GPU} at $(date -Is)"
    CUDA_VISIBLE_DEVICES="${GPU}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    conda run --no-capture-output -n medfactorgen \
      python -u scripts/run_pyhealth_eicu_sequence_llm.py \
        --task table15 \
        --model-id models/Qwen3-8B \
        --output-dir "${OUT}" \
        --representation semantic_compact \
        --max-items-per-field 0 \
        --max-seq-length 8192 \
        --max-steps 300 \
        --per-device-train-batch-size 1 \
        --gradient-accumulation-steps 8 \
        --per-device-eval-batch-size 1 \
        --training-loss label_only \
        --learning-rate 2e-4 \
        --warmup-ratio 0.03 \
        --logging-steps 10 \
        --save-steps 100 \
        --save-total-limit 2 \
        --bf16 \
        --eval-after-train \
      2>&1 | tee "${LOG}"
    exit "${PIPESTATUS[0]}"
  fi
  echo "[queue] no free GPU at $(date -Is); waiting 60s"
  sleep 60
done
