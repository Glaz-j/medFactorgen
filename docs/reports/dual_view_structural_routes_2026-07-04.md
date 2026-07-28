# Dual-View Structural Routes for EHR LLM Fine-Tuning

Date: 2026-07-04

## Motivation

The earlier evidence-prefix and logit-ensemble experiments showed that the full
EHR view and the selected-evidence view are complementary. However, late logit
fusion is mostly a post-hoc analysis tool. For a cleaner method story, the
fusion should become part of the model forward path.

The current structural route is therefore:

1. Encode the full EHR prompt with the shared sequence-classification LLM.
2. Encode a compact teacher-selected evidence prompt with the same shared LLM.
3. Fuse the two logits inside the model with a small trainable module.
4. Train the whole route with the original task label loss.

This keeps the task as supervised learning while making evidence selection a
model-internal calibration mechanism instead of a fixed prompt trick.

## Implemented Variants

All variants are implemented in:

`scripts/run_pyhealth_eicu_sequence_llm.py`

Shared switches:

```bash
--dual-view-mode evidence_only
--supervised-evidence-mode select_only
--supervised-evidence-teacher l2_logistic
```

### 1. Affine Dual-View Mixer

Switch:

```bash
--dual-view-fusion affine
```

Form:

```text
logits = w_full * logits_full + w_evidence * logits_evidence + bias
```

Interpretation:

This is the simplest model-internal replacement for late fusion. It learns
global weights but cannot decide differently for different patients.

### 2. Dynamic Logit Gate

Switch:

```bash
--dual-view-fusion logit_gate
```

Features used by the gate:

- full-view confidence
- evidence-view confidence
- confidence gap
- full/evidence prediction agreement
- centered-logit cosine similarity

Form:

```text
gate = sigmoid(W * features + b)
logits = gate * logits_full + (1 - gate) * logits_evidence + bias
```

Interpretation:

This is patient-level dynamic fusion. The model can learn to trust the full EHR
view for some cases and the evidence view for others.

### 3. Teacher-Prior Dynamic Gate

Switch:

```bash
--dual-view-fusion teacher_prior_gate
```

Additional features beyond `logit_gate`:

- teacher evidence confidence
- teacher/evidence prediction agreement

Interpretation:

The evidence selector does not directly add answers to the classifier. Instead,
its confidence becomes a structural prior for the LLM's dual-view gate. This is
currently the cleanest story among the three variants because the selector is an
interpretable calibration module, not just a prompt prefix.

## Pilot Results

All pilots below use:

- task: table15 readmission
- model: Qwen3-1.7B
- representation: semantic_compact
- max_seq_length: 4096
- dual_view_max_seq_length: 512
- bf16 + 4bit
- batch size: 2
- gradient accumulation: 4
- train/val/test caps: 128/64/64
- max_steps: 10

These are engineering pilots, not final metrics.

| Variant | Output | Train stability | Test loss | Test AUROC | Test PRAUC | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| affine | `results/pilot_table15_dualview_evidenceonly_l2logistic_semantic64_4096_seqcls_10step_bf16` | passed | 0.6725 | 0.5990 | 0.5344 | global weights updated |
| logit_gate | `results/pilot_table15_dualview_logitgate_l2logistic_semantic64_4096_seqcls_10step_bf16` | passed | 0.6659 | 0.5815 | 0.4918 | sample-level gate updated |
| teacher_prior_gate | `results/pilot_table15_dualview_teacherpriorgate_l2logistic_semantic64_4096_seqcls_10step_bf16` | passed | 0.6636 | 0.6133 | 0.5065 | teacher-prior gate updated |

Hardware notes:

- No OOM in any 4096-token pilot.
- Peak reserved memory was about 5.6GB in the dynamic gate pilots.
- Step time was roughly 7-9 seconds per optimizer step in the 10-step pilots.

## Current Recommendation

### After 10-Step Engineering Pilots

Initial priority for formal 1-epoch table15 runs was:

1. `teacher_prior_gate`
2. `logit_gate`
3. `affine`

Reason:

`teacher_prior_gate` is the most method-like route. It gives us a story where a
small evidence selector learns clinically meaningful anchors, and the LLM learns
when to trust those anchors versus the full EHR context.

### After 100-Step Aligned Pilots

We then ran a larger aligned pilot:

- task: table15 readmission
- model: Qwen3-1.7B
- representation: semantic_compact
- max_seq_length: 4096
- dual_view_max_seq_length: 512
- bf16 + 4bit
- batch size: 2
- gradient accumulation: 4
- train/val/test caps: 512/256/256
- max_steps: 100

| Variant | Output | Train runtime | Train loss | Val loss | Val AUROC | Val PRAUC | Test loss | Test AUROC | Test PRAUC | Test calibrated loss | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| affine | `results/pilot_table15_dualview_affine_l2logistic_semantic64_4096_seqcls_100step_train512_bf16` | 707.1s | 2.863 | 0.7106 | 0.5193 | 0.5404 | 0.7148 | 0.5531 | 0.5352 | 0.6923 | best short-run AUROC/PRAUC |
| logit_gate | `results/pilot_table15_dualview_logitgate_l2logistic_semantic64_4096_seqcls_100step_train512_bf16` | 732.2s | 2.824 | 0.7128 | 0.4978 | 0.5301 | 0.7174 | 0.5315 | 0.5082 | 0.6931 | gate weights moved to about 1e-3 |
| teacher_prior_gate | `results/pilot_table15_dualview_teacherpriorgate_l2logistic_semantic64_4096_seqcls_100step_train512_bf16` | 718.3s | 2.832 | 0.7132 | 0.4976 | 0.5238 | 0.7180 | 0.5232 | 0.5246 | 0.6928 | teacher-prior weights moved to about 1e-3 |

All three variants predicted the positive class for every validation/test row
before calibration. This means the 100-step pilots are still in an early
calibration regime. AUROC/PRAUC are more informative than F1 here, but the
all-positive behavior is a warning that short pilots are not enough to judge the
final method.

The short-run finding is slightly sobering:

- `affine` is the strongest 100-step pilot.
- `teacher_prior_gate` remains the cleanest method story, but it does not yet
  show metric advantage in short training.
- The dynamic gate parameters do learn, but the learned gate is still tiny
  relative to the base LoRA/classifier updates.

Updated priority:

1. Run `affine` as the strongest structural baseline.
2. Run `teacher_prior_gate` as the main method-candidate route.
3. Defer `logit_gate` unless full-run resources are abundant.

The key scientific question becomes:

> Does a teacher-prior evidence gate improve once the base LLM classifier is
> sufficiently trained, or is a simple affine dual-view mixer already enough?

## Full-Data 300-Step Medium Runs

I launched the two recommended routes with output names containing `1epoch`.
However, the script default is `--max-steps 300`, and the launch commands did
not explicitly set `--max-steps -1`. These runs are therefore full-data
300-optimizer-step runs, not true 1-epoch runs.

### Affine

Output:

`results/table15_readmission_sequence_llm_qwen3_1p7b_dualview_affine_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4`

Log:

`logs/table15_readmission_sequence_llm_qwen3_1p7b_dualview_affine_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4.log`

Train:

- runtime: 1979s
- train_loss: 2.586
- epoch: 0.07748
- after-train mixer: `full_weight=0.9992`, `evidence_weight=0.5007`

Validation:

- loss: 0.5977
- AUROC: 0.7137
- PRAUC: 0.7847
- F1: 0.6683
- positive_rate_pred: 0.4649

Test:

- loss: 0.5937
- AUROC: 0.7296
- PRAUC: 0.7757
- F1: 0.6729
- precision: 0.7433
- recall: 0.6147
- positive_rate_pred: 0.4541
- val-bias calibrated F1: 0.6799

### Teacher-Prior Gate

Output:

`results/table15_readmission_sequence_llm_qwen3_1p7b_dualview_teacherpriorgate_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4`

Log:

`logs/table15_readmission_sequence_llm_qwen3_1p7b_dualview_teacherpriorgate_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4.log`

Train:

- runtime: 2027s
- train_loss: 2.703
- epoch: 0.07748
- after-train gate: `gate_bias=0.6922`, `gate_weight` around 1e-3 scale

Validation:

- loss: 0.6303
- AUROC: 0.6854
- PRAUC: 0.7600
- F1: 0.6546
- positive_rate_pred: 0.5272

Test:

- loss: 0.6242
- AUROC: 0.7037
- PRAUC: 0.7514
- F1: 0.6633
- precision: 0.6836
- recall: 0.6442
- positive_rate_pred: 0.5175
- val-bias calibrated F1: 0.6769

### Interpretation

The 300-step runs already escape the all-positive regime seen in the 100-step
pilots. The sobering result is that `affine` clearly beats
`teacher_prior_gate` on loss, AUROC, PRAUC, and uncalibrated F1.

This suggests that the current teacher-prior design is not yet a strong
structural innovation. It may be over-constraining the final classifier rather
than giving the LLM a better way to attend to evidence. The next structural
direction should move evidence/selection/gating earlier into token
representations or attention paths, instead of only fusing final logits.

## Formal Commands

These are the corrected true-1-epoch table15 commands. Use GPUs that are
actually free at launch time. The important correction is explicit
`--max-steps -1`.

### Affine Structural Baseline

```bash
cd "/home/data_extra/mimic_eicu/mimic eicu/medFactorgen"

CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output -n medfactorgen python -u scripts/run_pyhealth_eicu_sequence_llm.py \
  --task table15 \
  --model-id models/Qwen3-1.7B \
  --output-dir results/table15_readmission_sequence_llm_qwen3_1p7b_dualview_affine_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4 \
  --representation semantic_compact \
  --max-items-per-field 64 \
  --max-seq-length 4096 \
  --dual-view-max-seq-length 512 \
  --training-loss sequence_classification \
  --supervised-evidence-mode select_only \
  --supervised-evidence-teacher l2_logistic \
  --evidence-max-items 8 \
  --dual-view-mode evidence_only \
  --dual-view-fusion affine \
  --dual-view-init-full-weight 1.0 \
  --dual-view-init-evidence-weight 0.5 \
  --classifier-head-init prior_bias_small_normal \
  --num-train-epochs 1 \
  --max-steps -1 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 4 \
  --per-device-eval-batch-size 4 \
  --learning-rate 5e-5 \
  --warmup-ratio 0 \
  --logging-steps 50 \
  --save-strategy no \
  --eval-after-train \
  --pretokenize-prompts \
  --load-in-4bit \
  --bf16 \
  --optim adamw_torch \
  2>&1 | tee logs/table15_readmission_sequence_llm_qwen3_1p7b_dualview_affine_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4.log
```

### Teacher-Prior Gate Method Candidate

```bash
cd "/home/data_extra/mimic_eicu/mimic eicu/medFactorgen"

CUDA_VISIBLE_DEVICES=3 conda run --no-capture-output -n medfactorgen python -u scripts/run_pyhealth_eicu_sequence_llm.py \
  --task table15 \
  --model-id models/Qwen3-1.7B \
  --output-dir results/table15_readmission_sequence_llm_qwen3_1p7b_dualview_teacherpriorgate_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4 \
  --representation semantic_compact \
  --max-items-per-field 64 \
  --max-seq-length 4096 \
  --dual-view-max-seq-length 512 \
  --training-loss sequence_classification \
  --supervised-evidence-mode select_only \
  --supervised-evidence-teacher l2_logistic \
  --evidence-max-items 8 \
  --dual-view-mode evidence_only \
  --dual-view-fusion teacher_prior_gate \
  --dual-view-init-full-weight 1.0 \
  --dual-view-init-evidence-weight 0.5 \
  --classifier-head-init prior_bias_small_normal \
  --num-train-epochs 1 \
  --max-steps -1 \
  --per-device-train-batch-size 2 \
  --gradient-accumulation-steps 4 \
  --per-device-eval-batch-size 4 \
  --learning-rate 5e-5 \
  --warmup-ratio 0 \
  --logging-steps 50 \
  --save-strategy no \
  --eval-after-train \
  --pretokenize-prompts \
  --load-in-4bit \
  --bf16 \
  --optim adamw_torch \
  2>&1 | tee logs/table15_readmission_sequence_llm_qwen3_1p7b_dualview_teacherpriorgate_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4.log
```

The plain `logit_gate` route is now a lower-priority ablation. If needed, use the
teacher-prior command and change `--dual-view-fusion teacher_prior_gate` to
`--dual-view-fusion logit_gate`, with matching output/log names.

## Open Questions

1. Whether teacher-prior gate remains better after a full epoch.
2. Whether the gate learns meaningful per-sample behavior or only a nearly
   constant mixture.
3. Whether the method transfers to table13/table14 or needs task-specific
   teacher calibration.
4. Whether adding a mild gate entropy or gate-range regularizer improves
   diversity without turning the story back into loss engineering.
