# EHR LLM Structural Evidence Routes

Date: 2026-07-04

Task focus: table15 eICU readmission with Qwen3-1.7B sequence classification.

## Why We Move Beyond Logit Fusion

The dual-view logit fusion experiments were useful diagnostics, but they are
still close to post-processing:

- full EHR prompt -> LLM logits
- evidence prompt -> LLM logits
- small mixer -> final logits

The 300-step full-data runs showed that the simple affine mixer outperformed
the more elaborate teacher-prior gate. This suggests that adding more logic at
the final-logit level is not enough. The more promising direction is to let
evidence alter internal model computation.

## Current Strong Baselines

### Teacher Evidence Prefix

Run:

`logs/table15_readmission_sequence_llm_qwen3_1p7b_supervised_evidence_prefix_l2logistic_semantic64_4096_seqcls_1epoch_bs2acc4.log`

Test:

- loss: 0.5138
- AUROC: 0.8225
- PRAUC: 0.8576
- F1: 0.7686

This is the strongest simple baseline. It is effective, but the story depends
on an external teacher-selected text prefix.

### Learned Attn Evidence Prefix

Run:

`logs/table15_readmission_sequence_llm_qwen3_1p7b_b_learned_attn_evidence_prefix_semantic64_4096_seqcls_1epoch_lr5e5_bs2acc4.log`

Test:

- loss: 0.5184
- AUROC: 0.8227
- PRAUC: 0.8534
- F1: 0.7651

This is close to the teacher prefix, but does not yet clearly beat it.

### Prefix-Conditioned GateRA

Run:

`logs/table15_readmission_sequence_llm_qwen3_1p7b_b_evgatera_prefixfilm_ctx96_1epoch_lr5e5_bs2acc4.log`

Test:

- loss: 0.5159
- AUROC: 0.8244
- PRAUC: 0.8548
- F1: 0.7667

This is a real structure change: evidence/prefix context modulates LoRA gates.
It slightly improves AUROC, though not PRAUC/F1.

### Warmstart Evidence Prefix + GateRA

Run:

`logs/table15_readmission_sequence_llm_qwen3_1p7b_gatera_warmstart_evidence_prefix_semantic64_4096_seqcls_1epoch_lr5e5_bs2acc4.log`

Test:

- loss: 0.5156
- AUROC: 0.8249
- PRAUC: 0.8566
- F1: 0.7657

This is currently the strongest structural-ish route by AUROC, but the margin
over the teacher prefix is small.

## New All-Candidate Evidence Routes

The new route aims to avoid directly relying on teacher-selected evidence.
Instead, the model receives all structured item candidates for the current
patient and learns a continuous evidence module from the label loss.

Code update:

- Added `--gatera-anchor-source {teacher,all_candidates}`.
- Fixed standalone eval so GateRA anchor source is no longer hardcoded to
  teacher.
- If soft evidence prefix and GateRA share the same anchor tensor, their anchor
  sources must match.

Compile check:

`python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`

passed.

### Route A: All-Candidate Soft Evidence Prefix

Smoke:

`logs/smoke_table15_softprefix_allcandidates_k32_8step.log`

Setup:

- max_steps: 8
- max_train/val/test: 128/64/64
- max_seq_length: 2048
- `--soft-evidence-prefix-tokens 8`
- `--soft-evidence-prefix-source all_candidates`
- `--soft-evidence-prefix-max-items 32`

Smoke result:

- OK
- train_runtime: 21.24s
- train_loss: 2.700
- max_reserved after eval: 5.547GB
- test AUROC: 0.5297
- test PRAUC: 0.4308

The metric is only a smoke signal. The important result is that the fully
learned all-candidate evidence prefix is stable and cheap.

### Route B: All-Candidate Soft Prefix + Evidence-Anchor GateRA

Smoke:

`logs/smoke_table15_softprefix_allcandidates_k32_gatera_anchorcross_8step.log`

Setup:

- all Route A settings
- `--gatera-mode gatera`
- `--gatera-target-scope attention`
- `--gatera-context-mode evidence_anchor_cross`
- `--gatera-anchor-source all_candidates`
- `--gatera-anchor-max-items 32`
- `--gatera-context-rank 8`

Smoke result:

- OK
- attention LoRA layers wrapped: 112
- trainable parameters: about 21.34M, 1.225%
- train_runtime: 37.61s
- train_loss: 2.668
- max_reserved after eval: 12.434GB
- test AUROC: 0.5908
- test PRAUC: 0.4584

This is a cleaner structural story than final-logit fusion:

- all patient candidates -> learned soft evidence prefix
- all patient candidates -> LoRA token-gate modulation
- full EHR remains available to the LLM classifier

The cost is substantially higher than Route A.

## Recommended Next Runs

Priority 1:

Run Route A for 600 steps on full table15.

Reason:

It is the cleanest story and cheapest experiment. If it approaches the
teacher-prefix baseline without teacher-selected evidence, it becomes a strong
method direction.

Priority 2:

Run Route B for 600 steps only if GPU time allows.

Reason:

It is structurally richer, but slower and more memory-heavy. It should be
treated as the main architecture candidate after Route A establishes the
all-candidate evidence signal.

Priority 3:

Keep teacher evidence prefix and prefixfilm GateRA as strong controls.

Reason:

They are currently the best measured routes and are necessary for a convincing
ablation story.

## Method Story Candidate

Working name:

Adaptive Evidence-Conditioned Tuning for EHR LLMs.

Core idea:

Instead of compressing EHR context or adding an external evidence prefix as a
post-hoc hint, learn a patient-specific evidence module over all structured EHR
events. The module can produce continuous evidence prefix tokens and optionally
modulate LoRA gates, so the LLM reads the full record while its adaptation path
is calibrated toward clinically relevant evidence.

This keeps the long-context premise intact and turns evidence from a heuristic
prompt into a trainable architectural component.

## 100-Step Pilot Results

Both pilots used table15, Qwen3-1.7B, sequence classification,
`semantic_compact`, `max_seq_length=2048`, `max_train/val/test=1024/512/512`,
and `max_steps=100`.

Route A: all-candidate learned soft evidence prefix.

- output: `results/pilot_table15_softprefix_allcandidates_k32_100step_train1024_seq2048`
- log: `logs/pilot_table15_softprefix_allcandidates_k32_100step_train1024_seq2048.log`
- train_runtime: 267.9s
- train_loss: 2.799
- max_reserved after eval: 5.602GB
- val loss/AUROC/PRAUC/F1: 0.6935 / 0.5310 / 0.5033 / 0.2385
- test loss/AUROC/PRAUC/F1: 0.6924 / 0.5207 / 0.4382 / 0.2155
- test positive_rate_pred: 0.1504

Route B: all-candidate soft prefix plus evidence-anchor GateRA cross.

- output: `results/pilot_table15_softprefix_allcandidates_k32_gatera_anchorcross_100step_train1024_seq2048`
- log: `logs/pilot_table15_softprefix_allcandidates_k32_gatera_anchorcross_100step_train1024_seq2048.log`
- train_runtime: 470.9s
- train_loss: 2.830
- max_reserved after eval: 11.793GB
- val loss/AUROC/PRAUC/F1: 0.7038 / 0.5291 / 0.5153 / 0.6491
- test loss/AUROC/PRAUC/F1: 0.7175 / 0.5077 / 0.4311 / 0.6011
- test positive_rate_pred: 1.0

Interpretation:

The all-candidate routes are runnable, but this first design is too weak. Route
A is stable and cheap, but under-selects positives. Route B is structurally more
interesting, but collapses to all-positive under short training. This suggests
that the next method should not merely pass all candidates into prefix/GateRA
modules. It should learn a patient-specific sparse focus distribution first, and
then use that focus distribution to create evidence prefix tokens and modulate
adapter/attention paths.

## Focus-Prior Evidence Selector

Code update:

`scripts/run_pyhealth_eicu_sequence_llm.py`

New arguments:

- `--soft-evidence-prefix-selector {query_attn,focus_prior}`
- `--soft-evidence-prefix-selector-top-k`
- `--soft-evidence-prefix-selector-temperature`

The default `query_attn` preserves the previous behavior. The new `focus_prior`
mode first learns a shared patient-specific focus distribution over evidence
anchors and then adds its log-probability as a structural prior to all soft
prefix attention heads. This creates a more explicit evidence bottleneck than
independent per-prefix attention.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK

### Smoke Results

Route C1: focus-prior soft prefix.

- log: `logs/smoke_table15_focusprior_softprefix_allcandidates_k32_top8_8step.log`
- source: all candidates
- max anchors: 32
- selector top-k: 8
- selector temperature: 0.7
- train_runtime: 20.23s
- train_loss: 2.668
- max_reserved after eval: 5.549GB
- test AUROC/PRAUC: 0.5831 / 0.4520

Route C2: focus-prior soft prefix plus evidence-anchor GateRA cross.

- log: `logs/smoke_table15_focusprior_softprefix_allcandidates_k32_top8_gatera_anchorcross_8step.log`
- train_runtime: 41.95s
- train_loss: 2.656
- max_reserved after eval: 12.436GB
- test AUROC/PRAUC: 0.5010 / 0.4137

### 100-Step Pilot Results

Both pilots used table15, Qwen3-1.7B, sequence classification,
`semantic_compact`, `max_seq_length=2048`, `max_train/val/test=1024/512/512`,
and `max_steps=100`.

Route C1: focus-prior soft prefix.

- output: `results/pilot_table15_focusprior_softprefix_allcandidates_k32_top8_100step_train1024_seq2048`
- log: `logs/pilot_table15_focusprior_softprefix_allcandidates_k32_top8_100step_train1024_seq2048.log`
- train_runtime: 259.8s
- train_loss: 2.790
- max_reserved after eval: 5.604GB
- val loss/AUROC/PRAUC/F1: 0.6957 / 0.4437 / 0.4589 / 0.3726
- test loss/AUROC/PRAUC/F1: 0.6975 / 0.5037 / 0.4335 / 0.4470
- test positive_rate_pred: 0.4180

Route C2: focus-prior soft prefix plus evidence-anchor GateRA cross.

- output: `results/pilot_table15_focusprior_softprefix_allcandidates_k32_top8_gatera_anchorcross_100step_train1024_seq2048`
- log: `logs/pilot_table15_focusprior_softprefix_allcandidates_k32_top8_gatera_anchorcross_100step_train1024_seq2048.log`
- train_runtime: 454.7s
- train_loss: 2.791
- max_reserved after eval: 11.797GB
- val loss/AUROC/PRAUC/F1: 0.6956 / 0.5104 / 0.4950 / 0.5522
- test loss/AUROC/PRAUC/F1: 0.7042 / 0.4763 / 0.4200 / 0.5158
- test positive_rate_pred: 0.7441

Interpretation:

The focus-prior selector is a useful structural negative result. It makes the
prediction distribution less degenerate than the original all-candidate prefix,
but it does not learn meaningful ranking from final classification loss alone.
The GateRA hybrid amplifies the weak selector signal and performs worse on test
ranking. This argues against scaling the fully end-to-end all-candidate selector
directly.

Next method direction:

Teacher-guided Focus Adapter.

1. Pretrain or warm-start the focus selector with a lightweight evidence teacher.
2. Use the selector to produce continuous evidence prefix tokens.
3. Optionally use the same selector summary to modulate GateRA/adapter paths.
4. Fine-tune the full EHR LLM classifier with the original task label loss.

This keeps the method architectural, but avoids asking a randomly initialized
selector to discover clinically useful focus solely through a weak downstream
classification signal.

## Teacher-Guided Focus Adapter

Code update:

`scripts/run_pyhealth_eicu_sequence_llm.py`

New pieces:

- `--soft-evidence-prefix-source teacher_first_all_candidates`
- `--gatera-anchor-source teacher_first_all_candidates`
- `--soft-evidence-prefix-teacher-loss-weight`

The new source prepends teacher-selected evidence anchors and fills the
remaining anchor slots with all structured candidates. The teacher loss aligns
the `focus_prior` selector distribution with a teacher-selected multi-hot
distribution. It does not fuse teacher logits into the prediction; it only
guides the attention/focus module.

Design lesson:

Hard top-k inside the selector is not suitable during warm-start. With
`selector_top_k=8` and teacher loss weight `0.2`, the loss jumped to about 10
because teacher targets could be excluded by the hard top-k mask. A softer
warm-start with `selector_top_k=0` and teacher loss weight `0.05` had a stable
loss around 3.3.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK

### Smoke Results

Hard top-k smoke:

- log: `logs/smoke_table15_teacher_guided_focusprior_k32_top8_loss02_8step.log`
- selector top-k: 8
- teacher loss weight: 0.2
- train_loss: 10.61
- test AUROC/PRAUC: 0.5400 / 0.4526
- interpretation: runnable, but not a good warm-start configuration.

Soft focus smoke:

- log: `logs/smoke_table15_teacher_guided_focusprior_k32_soft_loss005_8step.log`
- selector top-k: 0
- teacher loss weight: 0.05
- train_loss: 3.337
- max_reserved after eval: 5.549GB
- val AUROC/PRAUC: 0.5269 / 0.5913
- test AUROC/PRAUC: 0.5000 / 0.3990
- interpretation: stable and suitable for pilot testing.

### 100-Step Pilot Results

Both pilots used table15, Qwen3-1.7B, sequence classification,
`semantic_compact`, `max_seq_length=2048`, `max_train/val/test=1024/512/512`,
and `max_steps=100`.

The l2-logistic teacher was intentionally weak on held-out data:

- train AUROC: 0.9142
- val AUROC: 0.5542
- test AUROC: 0.5377

This means the teacher is better viewed as a bootstrap signal for focus, not as
a strong predictive oracle.

Route D1: teacher-guided focus adapter.

- output: `results/pilot_table15_teacher_guided_focusprior_k32_soft_loss005_100step_train1024_seq2048`
- log: `logs/pilot_table15_teacher_guided_focusprior_k32_soft_loss005_100step_train1024_seq2048.log`
- train_runtime: 265.1s
- train_loss: 3.480
- max_reserved after eval: 5.604GB
- val loss/AUROC/PRAUC/F1: 0.6970 / 0.5060 / 0.4882 / 0.6411
- val positive_rate_pred: 0.9453
- test loss/AUROC/PRAUC/F1: 0.7016 / 0.5326 / 0.4467 / 0.5941
- test positive_rate_pred: 0.9707

Route D2: teacher-guided focus adapter plus GateRA cross.

- output: `results/pilot_table15_teacher_guided_focusprior_k32_soft_loss005_gatera_anchorcross_100step_train1024_seq2048`
- log: `logs/pilot_table15_teacher_guided_focusprior_k32_soft_loss005_gatera_anchorcross_100step_train1024_seq2048.log`
- train_runtime: 455.1s
- train_loss: 3.498
- max_reserved after eval: 11.797GB
- val loss/AUROC/PRAUC/F1: 0.6998 / 0.5125 / 0.5274 / 0.5625
- val positive_rate_pred: 0.7070
- test loss/AUROC/PRAUC/F1: 0.7158 / 0.4514 / 0.4065 / 0.5000
- test positive_rate_pred: 0.7188

Interpretation:

Teacher guidance gives a small early-ranking improvement over the randomly
initialized focus selector, but joint training with the classification loss
pushes the model toward poorly calibrated positive-heavy predictions. GateRA
amplifies the imperfect selector and performs worse. The next structural route
should separate the phases:

1. Train or warm-start the selector/soft-prefix module to match teacher focus.
2. Freeze or slow the selector while training the LLM classifier on full EHR.
3. Optionally run a short, low-weight joint fine-tune.
4. Add GateRA only after the selector is stable.

This preserves the desired story: evidence is not a post-hoc prompt or logit
fusion component. It is a learned focus path that conditions the LLM while the
LLM still reads the complete EHR.

## Staged Selector Warm-Start

Motivation:

The joint teacher-guided focus adapter gave a small ranking signal but produced
positive-heavy predictions. A natural next attempt was to separate focus
learning from label learning:

1. Train only the soft evidence prefix/focus selector against teacher-selected
   evidence.
2. Load that adapter and train the normal sequence classifier with label loss.

Code additions:

- `--train-only-soft-evidence-prefix`
- `--sequence-label-loss-weight`

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK

Smoke results:

- Stage 1 selector-only 8-step:
  - log: `logs/smoke_table15_focusadapter_stage1_selectoronly_loss1_8step.log`
  - trainable soft-prefix parameters: 531,072
  - test AUROC/PRAUC on 64 samples: 0.5851 / 0.5256
- Stage 2 from stage 1 8-step:
  - log: `logs/smoke_table15_focusadapter_stage2_from_stage1_8step.log`
  - val AUROC/PRAUC on 64 samples: 0.5904 / 0.6117
  - test AUROC/PRAUC on 64 samples: 0.5667 / 0.4425

These smokes verified that saving, loading, freezing, and staged optimization
all work.

100-step results:

Route E1: selector-only warm-start.

- output: `results/pilot_table15_focusadapter_stage1_selectoronly_loss1_100step_train1024_seq2048`
- log: `logs/pilot_table15_focusadapter_stage1_selectoronly_loss1_100step_train1024_seq2048.log`
- train_runtime: 240.6s
- train_loss: 13.74
- max_reserved after eval: 5.262GB
- val loss/AUROC/PRAUC/F1: 0.7096 / 0.5003 / 0.4948 / 0.6473
- val positive_rate_pred: 0.9980
- test loss/AUROC/PRAUC/F1: 0.7254 / 0.4838 / 0.4074 / 0.6011
- test positive_rate_pred: 1.0000

Route E2: classifier training initialized from E1.

- output: `results/pilot_table15_focusadapter_stage2_from_stage1_loss0_100step_train1024_seq2048`
- log: `logs/pilot_table15_focusadapter_stage2_from_stage1_loss0_100step_train1024_seq2048.log`
- train_runtime: 255.8s
- train_loss: 2.786
- max_reserved after eval: 5.604GB
- val loss/AUROC/PRAUC/F1: 0.6957 / 0.5288 / 0.5091 / 0.6425
- val positive_rate_pred: 0.9727
- test loss/AUROC/PRAUC/F1: 0.7012 / 0.5003 / 0.4293 / 0.5836
- test positive_rate_pred: 0.9492

Interpretation:

Hard staged warm-start is not a good main route in the current form. The
selector-only phase does not learn a robust focus policy, and the second phase
does not recover from the positive-heavy calibration problem. It also performs
worse than the earlier joint teacher-guided focus adapter
(test AUROC/PRAUC: 0.5326 / 0.4467).

The useful lesson is architectural: the focus path and classifier need to
co-adapt. The next version should keep the auxiliary focus signal weak and
end-to-end, or replace sparse multi-hot CE with a cleaner positive-negative
ranking objective for the selector. GateRA should remain paused until the
selector produces stable ranking gains by itself.

## Positive-Mass Focus Supervision

Motivation:

The staged selector warm-start showed that sparse multi-hot CE is too rigid for
the selector. A softer alternative was added:

`--soft-evidence-prefix-teacher-loss-type positive_mass`

Instead of matching the full teacher multi-hot distribution, this loss only
maximizes the total focus probability placed on any teacher-selected anchor:

`loss = -log(sum_i focus_i * teacher_i)`

This asks the selector to focus somewhere inside the teacher evidence set
without forcing uniform probability over all teacher anchors.

Code addition:

- `--soft-evidence-prefix-teacher-loss-type {ce,positive_mass}`

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK

Smoke:

- output: `results/smoke_table15_focusadapter_positive_mass_loss005_8step`
- log: `logs/smoke_table15_focusadapter_positive_mass_loss005_8step.log`
- train_loss: 2.916
- val AUROC/PRAUC: 0.5362 / 0.5872
- test AUROC/PRAUC: 0.4462 / 0.3806

100-step pilot:

- output: `results/pilot_table15_focusadapter_positive_mass_loss005_100step_train1024_seq2048`
- log: `logs/pilot_table15_focusadapter_positive_mass_loss005_100step_train1024_seq2048.log`
- train_runtime: 257.6s
- train_loss: 3.060
- max_reserved after eval: 5.604GB
- val loss/AUROC/PRAUC/F1: 0.7009 / 0.4651 / 0.4573 / 0.6322
- val positive_rate_pred: 0.8789
- test loss/AUROC/PRAUC/F1: 0.7102 / 0.4632 / 0.4020 / 0.5636
- test positive_rate_pred: 0.8594

Interpretation:

Positive-mass supervision is not enough. It is softer than multi-hot CE, but it
does not fix the core failure mode: the focus module, LoRA path, and classifier
head still co-adapt poorly early in training, producing unstable logit scale and
positive-heavy predictions.

The next architectural idea should therefore be a stability mechanism, not
another teacher-loss variant:

1. Inject focus through a residual gate initialized near zero, so the model
   starts close to the ordinary sequence-classification baseline.
2. Let the gate grow only if the focus prefix helps the label loss.
3. Add light logit-margin or calibration regularization if needed to prevent
   all-positive/all-negative collapse.
4. Keep evidence teacher signals weak and optional; the main method should be
   a learned attention/focus controller, not supervised evidence imitation.

## Residual/Gated Focus Adapter

Motivation:

The direct soft-prefix routes perturb the LLM immediately because they prepend
virtual tokens. Even if those virtual tokens are small, the original EHR tokens
shift positions. To test a more stable structural controller, a residual
injection mode was added:

`--soft-evidence-prefix-injection residual_all`

This mode:

- computes the same evidence-conditioned soft-prefix representation;
- averages the prefix tokens into one evidence residual vector;
- multiplies it by a learnable sigmoid gate;
- adds it to the original token embeddings;
- does not change sequence length or token positions.

With `--soft-evidence-prefix-gate-init 0.01`, the model should begin close to
the ordinary sequence-classification baseline.

Code additions:

- `--soft-evidence-prefix-injection {prepend,gated_prepend,residual_all}`
- `--soft-evidence-prefix-gate-init`

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK

Smoke:

- output: `results/smoke_table15_focusadapter_residual_all_gate001_8step`
- log: `logs/smoke_table15_focusadapter_residual_all_gate001_8step.log`
- initial gate value: 0.0100
- train_loss: 2.642
- val AUROC/PRAUC: 0.5484 / 0.5772
- test AUROC/PRAUC: 0.4744 / 0.4075

100-step pilot:

- output: `results/pilot_table15_focusadapter_residual_all_gate001_100step_train1024_seq2048`
- log: `logs/pilot_table15_focusadapter_residual_all_gate001_100step_train1024_seq2048.log`
- train_runtime: 254.4s
- train_loss: 2.808
- max_reserved after eval: 5.455GB
- val loss/AUROC/PRAUC/F1: 0.6971 / 0.4693 / 0.4709 / 0.5964
- val positive_rate_pred: 0.8359
- test loss/AUROC/PRAUC/F1: 0.7004 / 0.5020 / 0.4288 / 0.5631
- test positive_rate_pred: 0.8398
- final gate value: 0.0100015

Interpretation:

Residual injection prevents the evidence path from dominating early, but it is
too conservative in the current form. The scalar gate barely opens, so the
model mostly behaves like a weakly trained ordinary classifier while still
paying the cost of the evidence path. This is a useful negative result:
stability alone is not enough; the focus controller also needs a mechanism that
lets useful evidence enter when it improves the task loss.

Important control:

A prior full-data table15 run with a stronger `attn_mlp` teacher and
soft-prefix/distillation was substantially better:

- log:
  `logs/table15_readmission_sequence_llm_qwen3_1p7b_softprefix_distill_selectonly_k16_attnteacher_semantic64_4096_seqcls_600step_lr5e5_bs1acc8_lam0p2.log`
- val AUROC/PRAUC: 0.8161 / 0.8601
- test AUROC/PRAUC: 0.8113 / 0.8444
- test positive_rate_pred: 0.4184

This changes the interpretation of the small 100-step ablations. The LLM
sequence-classification route is viable; the weak l2 teacher and tiny 1024-row
pilots are mainly stress tests for structural stability. The next route should
use the strong teacher setting and make the architectural contribution around a
teacher-bootstrapped focus controller, not around swapping auxiliary losses.

## Strong Teacher Cache And Structural Injection Ablation

Why this was needed:

The first strong-teacher structural runs repeated the `attn_mlp` evidence
construction inside every ablation. This was not scalable: two parallel runs
spent hours on CPU before model loading. The evidence construction step should
be shared across structural variants.

Code additions:

- `--supervised-evidence-cache-dir`
- `--supervised-evidence-cache-mode {off,auto,refresh,readonly}`
- `--supervised-evidence-deepset-device {cpu,cuda,auto}`

The cache stores per-split JSONL rows with:

- `row_idx`
- `visit_id`
- `patient_id`
- `label`
- `teacher_evidence`
- `teacher_logits`

On load, the script validates row count, visit id, patient id, and label before
attaching cached evidence to each row. This makes prompt/prefix/residual/router
ablations share exactly the same focus signal.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK
- logodds cache smoke:
  - refresh write succeeded
  - readonly load succeeded
  - prompt rewriting from cached evidence succeeded
- `attn_mlp` CUDA teacher smoke:
  - CUDA teacher path worked
  - cache write succeeded

Strong teacher cache:

- cache:
  `datasets/cache/evidence/table15_attnmlp_k8_trainfull_eval512_semantic64`
- build log:
  `logs/cachebuild_table15_attnmlp_k8_trainfull_eval512_semantic64.log`
- setting:
  - table15 readmission
  - train=30973
  - val/test=512 each
  - `semantic_compact`
  - `max_items_per_field=64`
  - `attn_mlp`
  - top-k evidence=8
  - neural teacher device=`cuda`
  - neural teacher batch size=1024
  - neural teacher epochs=8
- teacher-only:
  - train AUROC/PRAUC: 0.7955 / 0.8407
  - val AUROC/PRAUC: 0.6096 / 0.5880
  - test AUROC/PRAUC: 0.6376 / 0.5575

The 512-row quick val/test splits are weaker than the prior full-eval
strong-teacher result, so the following runs should be read as structural
screening, not final performance.

Shared 100-step ablation setting:

- Qwen3-1.7B
- full train split
- val/test 512 rows
- max sequence length 4096
- 4-bit LoRA
- max steps 100
- batch size 1, gradient accumulation 8
- teacher distillation weight 0.2
- same evidence cache loaded in readonly mode

Results:

| Route | Injection | Gate Init / Final | Val AUROC / PRAUC | Test AUROC / PRAUC | Test Positive Rate |
|---|---|---:|---:|---:|---:|
| Prefix control | `prepend` | 0.01 / 0.0100 | 0.5310 / 0.5032 | 0.5340 / 0.4478 | 0.3008 |
| Residual focus | `residual_all` | 0.10 / 0.1000 | 0.5551 / 0.5174 | 0.5673 / 0.4808 | 0.2969 |
| Gated prefix | `gated_prepend` | 0.10 / 0.1000 | 0.4794 / 0.4825 | 0.5220 / 0.4496 | 0.8691 |

Interpretation:

`residual_all` is the only positive structural signal in this screen. With the
same evidence cache and the same training budget, it improves over prepend by
roughly +0.033 test AUROC and +0.033 test PRAUC.

`gated_prepend` is a useful negative result. Simply gating prefix tokens does
not solve the problem; it collapses toward positive-heavy predictions. This
suggests that the core innovation should not be a prompt/prefix trick.

The scalar gate barely changes in all three variants. Therefore, a single
global evidence gate is probably too weak. The next architectural step should
make the focus controller token-level, layer-level, or parameter-level.

Most promising next route:

1. Keep the full EHR context.
2. Use teacher-selected evidence only to bootstrap or supervise a small focus
   state.
3. Inject that focus state inside the model through one of:
   - token-level focus gates,
   - layer-wise residual focus adapters,
   - evidence-conditioned LoRA/router scales.
4. Frame the method as an Evidence-Conditioned Focus Adapter, not as evidence
   prefixing.

## Token-Level Focus Gate Screen

Motivation:

`residual_all` was the first positive structural signal, but it injects the
same evidence residual into every token. The scalar evidence gate also barely
moved. A more structural version should let the evidence state modulate
individual EHR tokens.

Implementation:

Added a new injection mode:

`--soft-evidence-prefix-injection token_gate`

This mode:

- keeps the original EHR sequence length;
- computes the evidence-conditioned soft residual from evidence anchors;
- computes a per-token gate from token embeddings plus the evidence residual;
- injects the evidence residual with token-specific strength;
- stores `token_gate_mean` and `token_gate_p95` in the saved adapter state.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK
- 4-step smoke:
  - output:
    `results/smoke_table15_attnmlp_token_gate_gate01_refreshcache_4step`
  - log:
    `logs/smoke_table15_attnmlp_token_gate_gate01_refreshcache_4step.log`
  - forward/backward/eval: OK
  - final scalar gate: 0.10001
  - final token gate mean/p95: 0.1019 / 0.1157

100-step quick run:

- output:
  `results/pilot_table15_attnmlp_token_gate_gate01_cache_distill02_100step_eval512_seq4096`
- log:
  `logs/pilot_table15_attnmlp_token_gate_gate01_cache_distill02_100step_eval512_seq4096.log`
- same setting as the previous injection ablation:
  - Qwen3-1.7B
  - full train
  - val/test 512 rows
  - max sequence length 4096
  - same strong evidence cache in readonly mode
  - teacher distillation weight 0.2
  - max steps 100

Updated results:

| Route | Injection | Gate / Token Stats | Val AUROC / PRAUC | Test AUROC / PRAUC | Test Positive Rate |
|---|---|---:|---:|---:|---:|
| Prefix control | `prepend` | scalar 0.0100 | 0.5310 / 0.5032 | 0.5340 / 0.4478 | 0.3008 |
| Residual focus | `residual_all` | scalar 0.1000 | 0.5551 / 0.5174 | 0.5673 / 0.4808 | 0.2969 |
| Gated prefix | `gated_prepend` | scalar 0.1000 | 0.4794 / 0.4825 | 0.5220 / 0.4496 | 0.8691 |
| Token focus | `token_gate` | scalar 0.1001; mean 0.1304; p95 0.1599 | 0.4848 / 0.4752 | 0.5012 / 0.4229 | 1.0000 |

Interpretation:

The token gate does open more than the scalar gate, but it opens in the wrong
way. Instead of learning sparse focus, it injects evidence broadly and collapses
to all-positive predictions. This is a useful negative result: token-level
modulation is not enough unless the token focus mechanism has competition or
sparsity.

Implication for the next method design:

- Avoid independent sigmoid gates over all tokens.
- Prefer one of:
  - softmax/top-k token focus, so tokens compete for limited evidence mass;
  - explicit sparse/entropy regularization on token gates;
  - layer-wise focus adapter, where evidence enters only selected upper layers;
  - evidence-conditioned LoRA/router, where focus controls parameter paths
    rather than directly adding residual to every token.

Current best structural signal remains `residual_all`, but the publishable
method should evolve toward a constrained focus controller rather than a free
token gate.

## Constrained Token Softmax Focus Screen

Motivation:

The independent `token_gate` variant showed that token-level modulation can
open, but it opens in an unhealthy way. The model assigns evidence residuals
too broadly and collapses to all-positive predictions. The next hypothesis was
that token focus needs competition: tokens should share a limited evidence
budget instead of making independent sigmoid decisions.

Implementation:

Added a new injection mode:

`--soft-evidence-prefix-injection token_softmax`

Additional arguments:

- `--soft-evidence-prefix-token-gate-top-k`
- `--soft-evidence-prefix-token-gate-temperature`

This mode:

- reuses the evidence-conditioned token scoring MLP from `token_gate`;
- masks invalid tokens and optionally keeps only top-k token scores;
- applies softmax over tokens, so tokens compete for evidence mass;
- scales the selected-token evidence residual by the learned scalar gate;
- stores `token_gate_mean`, `token_gate_p95`, `token_gate_max`, and
  `token_gate_active_rate` in the saved adapter state.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK
- fp16 4-step smoke:
  - output:
    `results/smoke_table15_attnmlp_token_softmax_top64_gate01_refreshcache_4step`
  - log:
    `logs/smoke_table15_attnmlp_token_softmax_top64_gate01_refreshcache_4step.log`
  - forward/backward/eval completed, but grad norm overflowed in fp16
  - final token stats:
    mean 0.0051, p95 0.0869, max 0.0988, active rate 0.0555
- bf16 4-step smoke:
  - output:
    `results/smoke_table15_attnmlp_token_softmax_top64_gate01_bf16_refreshcache_4step`
  - log:
    `logs/smoke_table15_attnmlp_token_softmax_top64_gate01_bf16_refreshcache_4step.log`
  - forward/backward/eval completed with normal grad norms
  - final token stats:
    mean 0.0051, p95 0.0910, max 0.1024, active rate 0.0531

100-step quick run:

- output:
  `results/pilot_table15_attnmlp_token_softmax_top64_gate01_cache_distill02_100step_eval512_seq4096_bf16`
- log:
  `logs/pilot_table15_attnmlp_token_softmax_top64_gate01_cache_distill02_100step_eval512_seq4096_bf16.log`
- setting:
  - Qwen3-1.7B
  - full train split
  - val/test 512 rows
  - max sequence length 4096
  - same strong evidence cache in readonly mode
  - teacher distillation weight 0.2
  - top-k token focus 64
  - bf16
  - max steps 100
- train runtime: 517.9s
- train loss: 8.724

Updated comparison:

| Route | Injection | Gate / Token Stats | Val AUROC / PRAUC | Test AUROC / PRAUC | Test Positive Rate |
|---|---|---:|---:|---:|---:|
| Prefix control | `prepend` | scalar 0.0100 | 0.5310 / 0.5032 | 0.5340 / 0.4478 | 0.3008 |
| Residual focus | `residual_all` | scalar 0.1000 | 0.5551 / 0.5174 | 0.5673 / 0.4808 | 0.2969 |
| Gated prefix | `gated_prepend` | scalar 0.1000 | 0.4794 / 0.4825 | 0.5220 / 0.4496 | 0.8691 |
| Independent token gate | `token_gate` | scalar 0.1001; mean 0.1304; p95 0.1599 | 0.4848 / 0.4752 | 0.5012 / 0.4229 | 1.0000 |
| Constrained token focus | `token_softmax` | scalar 0.1000; mean 0.0073; p95 0.0817; max 0.0922; active 0.0857 | 0.5058 / 0.4888 | 0.5571 / 0.4771 | 0.4512 |

Interpretation:

`token_softmax` fixes the main failure mode of `token_gate`: it no longer
collapses to all-positive predictions, and its token statistics show sparse
evidence use. However, it still does not beat the simpler `residual_all`
baseline. This suggests that constrained token focus is healthier than
independent token gating, but injecting a residual only once at the input
embedding level is probably too weak.

Design implication:

The next publishable architecture should keep the constrained focus controller,
but use it to modulate internal computation rather than merely adding an input
residual. The most promising next variants are:

- constrained focus + layer-wise residual adapters;
- constrained focus + evidence-conditioned LoRA/GateRA scales;
- constrained focus + attention-bias router.

Story direction:

The method should not be framed as evidence prompt engineering. A stronger
story is Evidence-Conditioned Focus Control: use structured clinical evidence
to learn a constrained controller that calibrates how an LLM reads a full EHR
context.

## Route 5: Evidence-To-Adapter GateRA

The next structural variant moves evidence from the input representation into
the adapter path itself. Instead of adding evidence as prefix text or as an
input embedding residual, teacher-selected anchors condition the GateRA gate
used by LoRA layers.

Implementation:

- added `--gatera-context-mode evidence_anchor_focus_cross`;
- added `--gatera-anchor-focus-top-k`;
- added `--gatera-anchor-focus-temperature`;
- added a learnable anchor focus scorer over teacher-selected evidence anchors;
- applies masked optional top-k softmax over anchors;
- pools focused anchors and uses the result in a GateRA cross branch;
- records runtime stats for gate and anchor focus behavior.

Important engineering fix:

The anchor representation lives in model hidden size, while each LoRA-wrapped
module can have a different `in_features`. For all-layer GateRA, anchor-side
projection therefore must use the model hidden size, not the wrapped module
input dimension. The implementation now infers `anchor_feature_dim=2048` for
Qwen3-1.7B and keeps token-side projections module-specific.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK
- 4-step smoke:
  - output:
    `results/smoke_table15_gatera_anchor_focus_cross_top4_scale01_4step`
  - log:
    `logs/smoke_table15_gatera_anchor_focus_cross_top4_scale01_4step.log`
  - wrapped layers: 196
  - trainable params: 39,062,026
  - train/eval completed

Smoke runtime stats:

- `gate_mean`: 0.9491
- `gate_entropy`: 0.2013
- `anchor_focus_entropy`: 1.3863
- `anchor_focus_effective`: 4.0
- `anchor_focus_max`: 0.2501
- `anchor_focus_active_rate`: 0.5

100-step quick run:

- output:
  `results/pilot_table15_gatera_anchor_focus_cross_top4_scale01_cache_distill02_100step_eval512_seq4096_bf16`
- log:
  `logs/pilot_table15_gatera_anchor_focus_cross_top4_scale01_cache_distill02_100step_eval512_seq4096_bf16.log`
- setting:
  - Qwen3-1.7B
  - table15/readmission
  - semantic compact representation
  - max sequence length 4096
  - same strong evidence cache in readonly mode
  - teacher distillation weight 0.2
  - GateRA target scope `all`
  - context mode `evidence_anchor_focus_cross`
  - context rank 16
  - context scale 0.1
  - anchor focus top-k 4
  - bf16
  - max steps 100
- train runtime: 1899s
- train loss: 9.013
- peak allocated: 12.101GB
- peak reserved: 21.283GB

Updated comparison:

| Route | Structural Injection | Val AUROC / PRAUC | Test AUROC / PRAUC | Test Positive Rate | Note |
|---|---|---:|---:|---:|---|
| Residual focus | input residual | 0.5551 / 0.5174 | 0.5673 / 0.4808 | 0.2969 | strongest minimal signal |
| Constrained token focus | token-softmax residual | 0.5058 / 0.4888 | 0.5571 / 0.4771 | 0.4512 | fixes all-positive collapse |
| Evidence-to-adapter GateRA | anchor-focused GateRA cross | 0.4890 / 0.4848 | 0.5733 / 0.4836 | 0.4355 | slightly higher test AUROC, unstable val, slow |

Final GateRA runtime stats:

- `gate_mean`: 0.9466
- `gate_entropy`: 0.2046
- `anchor_focus_entropy`: 1.3863
- `anchor_focus_effective`: 4.0
- `anchor_focus_max`: 0.2501
- `anchor_focus_active_rate`: 0.5

Interpretation:

This route is the cleanest step away from post-hoc fusion: evidence directly
conditions the internal adapter pathway. However, the current all-layer design
is too heavy and not yet selective. The anchor focus remains almost exactly
uniform over the top four anchors, so the model is not really learning to route
through specific evidence. The test AUROC is slightly above `residual_all`, but
the validation AUROC is poor and the runtime cost is much higher.

Design implication:

The publishable direction remains evidence-conditioned internal adaptation, but
the mechanism should be lighter and more stable:

- compute a shared evidence controller once and reuse it across layers;
- restrict adapter modulation to attention layers or upper layers;
- try evidence-biased attention logits instead of all-layer LoRA gate cross
  conditioning;
- use controller outputs as low-dimensional layer-wise scales instead of
  recomputing anchor cross features in every wrapped module.

Recommended story:

Full EHR context length is not the core bottleneck. The real problem is sparse
clinical evidence calibration inside a long context. The next method should be
framed as Evidence-Conditioned Adaptation or Evidence-Conditioned Focus Control,
not evidence prompt engineering.

## Route 6: Shared Evidence Controller For Attention GateRA

The previous evidence-to-adapter route recomputed an anchor focus scorer inside
each wrapped LoRA layer. That version was structurally interesting but too slow
and unstable. Route 6 keeps the same evidence-to-adapter idea, but turns the
anchor focus module into a model-level shared controller.

Design:

- compute teacher evidence anchors once per batch;
- pass anchors through one shared `SharedAnchorFocusController`;
- produce one batch-level `focused_anchor`;
- reuse that `focused_anchor` across all wrapped GateRA layers;
- restrict GateRA modulation to attention layers.

Implementation:

- added `--gatera-context-mode evidence_anchor_shared_cross`;
- added `SharedAnchorFocusController`;
- `build_gatera_evidence_context` now computes and stores `focused_anchor`;
- LoRA layers in this mode only apply token/context cross projections;
- `gatera_shared_anchor_focus.*` is saved and loaded through `gatera_state.pt`;
- runtime stats are collected from the shared controller.

Validation:

- `python -m py_compile scripts/run_pyhealth_eicu_sequence_llm.py`: OK
- 4-step smoke:
  - output:
    `results/smoke_table15_gatera_anchor_shared_cross_attention_top4_scale01_4step`
  - log:
    `logs/smoke_table15_gatera_anchor_shared_cross_attention_top4_scale01_4step.log`
  - target scope: attention
  - wrapped layers: 112
  - trainable params: 25,038,995
  - train/eval completed
  - saved shared controller tensors: 4

100-step quick run:

- output:
  `results/pilot_table15_gatera_anchor_shared_cross_attention_top4_scale01_cache_distill02_100step_eval512_seq4096_bf16`
- log:
  `logs/pilot_table15_gatera_anchor_shared_cross_attention_top4_scale01_cache_distill02_100step_eval512_seq4096_bf16.log`
- setting:
  - Qwen3-1.7B
  - table15/readmission
  - semantic compact representation
  - max sequence length 4096
  - same strong evidence cache in readonly mode
  - teacher distillation weight 0.2
  - GateRA target scope `attention`
  - context mode `evidence_anchor_shared_cross`
  - context rank 16
  - context scale 0.1
  - anchor focus top-k 4
  - bf16
  - max steps 100
- train runtime: 988.2s
- train loss: 9.056
- peak allocated: 9.431GB
- peak reserved: 15.330GB

Updated comparison:

| Route | Structural Injection | Val AUROC / PRAUC | Test AUROC / PRAUC | Test Positive Rate | Runtime |
|---|---|---:|---:|---:|---:|
| Residual focus | input residual | 0.5551 / 0.5174 | 0.5673 / 0.4808 | 0.2969 | baseline |
| Constrained token focus | token-softmax residual | 0.5058 / 0.4888 | 0.5571 / 0.4771 | 0.4512 | 517.9s |
| Evidence-to-adapter GateRA | all-layer anchor-focused cross | 0.4890 / 0.4848 | 0.5733 / 0.4836 | 0.4355 | 1899s |
| Shared attention GateRA | shared anchor cross, attention only | 0.5115 / 0.5060 | 0.5763 / 0.4807 | 0.4824 | 988.2s |

Runtime stats:

- `gate_mean`: 0.9467
- `gate_entropy`: 0.2039
- `anchor_focus_entropy`: 1.3863
- `anchor_focus_effective`: 4.0
- `anchor_focus_max`: 0.2501
- `anchor_focus_active_rate`: 0.5

Interpretation:

This route is a better engineering point than the all-layer anchor-focused
GateRA variant. It is faster, uses less memory, has fewer trainable parameters,
and gives the best 100-step test AUROC among the structural evidence-to-adapter
variants. However, it still does not solve the central selection problem: the
shared anchor focus remains almost uniform over the top four anchors.

Conclusion:

Shared evidence controllers are the right direction for efficiency and method
cleanliness. But the current GateRA cross mechanism is probably not the best
place to enforce evidence focus. The next route should move from
evidence-conditioned adapter gates to evidence-biased attention, where the
controller directly changes what the LLM attends to in the full EHR context.

## Route 7: Token-To-Anchor Attention Inside GateRA

This route tests whether a more expressive evidence-to-adapter interaction is
useful. Instead of pooling anchors into one shared vector, each token attends
over teacher-selected evidence anchors inside each attention-scope GateRA layer.

Setting:

- output:
  `results/pilot_table15_gatera_anchor_attn_attention_scale01_cache_distill02_100step_eval512_seq4096_bf16`
- log:
  `logs/pilot_table15_gatera_anchor_attn_attention_scale01_cache_distill02_100step_eval512_seq4096_bf16.log`
- Qwen3-1.7B
- table15/readmission
- semantic compact representation
- max sequence length 4096
- same strong evidence cache in readonly mode
- teacher distillation weight 0.2
- GateRA target scope `attention`
- context mode `evidence_anchor_attn`
- context rank 16
- context scale 0.1
- bf16
- max steps 100

Resource profile:

- wrapped layers: 112
- trainable params: 28,678,114
- train runtime: 1073s
- train loss: 9.072
- peak allocated: 9.501GB
- peak reserved: 15.312GB

Comparison:

| Route | Structural Injection | Val AUROC / PRAUC | Test AUROC / PRAUC | Test Positive Rate | Runtime |
|---|---|---:|---:|---:|---:|
| Shared attention GateRA | shared anchor cross, attention only | 0.5115 / 0.5060 | 0.5763 / 0.4807 | 0.4824 | 988.2s |
| Anchor-attn GateRA | token-to-anchor attention inside GateRA | 0.5058 / 0.5050 | 0.5705 / 0.4843 | 0.4844 | 1073s |

Runtime stats:

- `gate_mean`: 0.9452
- `gate_entropy`: 0.2075
- anchor focus stats: null, because this route does not use a shared top-k
  anchor focus distribution.

Interpretation:

The more expressive token-to-anchor attention does not improve the main AUROC
metric and costs more than shared cross. It slightly improves test PRAUC, but
the gain is too small to justify the additional complexity. This suggests that
adding more computation inside GateRA is not the right way to obtain evidence
focus.

Design implication:

The strongest current structural point is still the shared evidence controller.
The next serious route should not keep adding GateRA complexity. It should move
the evidence signal closer to the actual attention mechanism, for example via
evidence-biased attention logits or a shared controller that produces simple
layer-wise scales.
