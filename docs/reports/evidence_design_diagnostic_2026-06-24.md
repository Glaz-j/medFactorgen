# Evidence Design Diagnostic, 2026-06-24

## Background

The EHRMind-style RLVR pilot on table15 ran successfully but performed poorly:
the model mostly learned format/category prior and produced nearly all-positive
scores. The first evidence bottleneck pilot also underperformed label-only
training because the selector was free-form and unanchored: it often copied
positional IDs such as `C1 C2 C3` or `D1 D2 ...`, rather than selecting
discriminative clinical evidence.

To separate "evidence does not exist" from "our selector is bad", I added an
offline diagnostic teacher:

- Script: `scripts/analyze_pyhealth_evidence_teacher.py`
- Inputs: same PyHealth task splits and same evidence candidates as
  `scripts/run_pyhealth_eicu_sequence_llm.py`
- Teacher signal: train-split per-item class association by smoothed log-odds
- Sparse bottleneck evaluation: per sample, keep only the 8 class-agnostic
  strongest candidate items, then score from those items

This diagnostic is not the final method. It tells us whether sparse item-level
evidence is a plausible supervision target.

## Results

| Task | Evidence score | Val | Test | Interpretation |
| --- | --- | ---: | ---: | --- |
| table15 readmission | full item log-odds AUROC/PRAUC | 0.7566 / 0.8127 | 0.7578 / 0.7951 | Item evidence is strongly predictive. |
| table15 readmission | top-8 item log-odds AUROC/PRAUC | 0.7953 / 0.8436 | 0.7906 / 0.8301 | Sparse evidence is better than all items. |
| table13 mortality | full item log-odds AUROC/PRAUC | 0.6822 / 0.1407 | 0.6831 / 0.1410 | Ranking signal exists, but positives are rare. |
| table13 mortality | top-8 item log-odds AUROC/PRAUC | 0.6881 / 0.1398 | 0.6936 / 0.1659 | Sparse evidence helps a little; calibration is essential. |
| table14 LOS | full item log-odds macro OVR AUROC | 0.5125 | 0.5042 | Single item presence is nearly useless. |
| table14 LOS | top-8 item log-odds macro OVR AUROC | 0.5335 | 0.5277 | Sparse item evidence remains weak. |

Artifacts:

- `results/table15_evidence_teacher_logodds_semantic64_full_topk/metrics.json`
- `results/table13_evidence_teacher_logodds_semantic64_full_topk/metrics.json`
- `results/table14_evidence_teacher_logodds_semantic64_full_topk/metrics.json`
- Each output dir also includes `top_items.csv` and `evidence_examples.jsonl`.

## Diagnosis

The current generative evidence bottleneck failed for structural reasons:

1. The evidence IDs are positional, not semantic. `C1` often means "the first
   condition", so the model can learn a positional shortcut.
2. There is no teacher anchor. The model receives weak RL pressure after it has
   already emitted a sequence of IDs, so early exploration is noisy.
3. The evidence reward is too indirect. `-CE(evidence) + CE(drop)` is useful
   only after the predictor is already somewhat reliable.
4. Length and invalid penalties are too small relative to label CE, so the
   selector tends to dump many common IDs.
5. For imbalanced tasks such as mortality, raw evidence scores need calibration;
   otherwise threshold behavior is bad even when ranking improves.

## Design Recommendation

Use a staged evidence system rather than direct free-form RL evidence.

### Stage 1: Offline Evidence Teacher

Build an evidence cache for each task:

- Candidate items: `C#`, `P#`, `D#` with semantic text.
- Teacher score: start with smoothed log-odds; later replace or ensemble with
  model attribution such as leave-one-out drop, gradient x embedding, or
  trained RNN/LLM attribution.
- Selection: class-agnostic top-k by absolute class association for inference
  realism; label-aware top-k can be used only as an oracle/upper-bound analysis.

For table15, top-8 log-odds evidence is already strong enough to be a useful
teacher.

### Stage 2: Teacher-Forced Evidence Supervision

Before RL, train the model to output the teacher evidence IDs:

`L = L_label(full EHR) + lambda * L_label(teacher evidence) + mu * L_select`

Where:

- `L_label(full EHR)` keeps the normal predictor strong.
- `L_label(teacher evidence)` forces selected evidence to be sufficient.
- `L_select` is supervised CE over the evidence ID list or a set-F1/coverage
  objective over generated IDs.

This prevents the `C1 C2 C3` shortcut because the selector is anchored to
observed useful items.

### Stage 3: Self-Selection / RL Fine-Tuning

Only after Stage 2 should the model generate evidence itself. Reward should mix:

- Label correctness or label CE improvement from evidence-only prompt.
- Comprehensiveness: removing selected evidence should hurt prediction.
- Similarity to teacher evidence, at least during early RL.
- Compactness and validity penalties.
- Calibration-aware reward for imbalanced binary tasks.

This turns evidence generation into a controlled action instead of free-form
exploration.

## Task-Specific Implications

### table15 Readmission

This is the best first target for evidence innovation. Sparse top-8 evidence
has AUROC 0.7906 and PRAUC 0.8301 on test, so evidence bottleneck is plausible.
Next experiment should be teacher-forced evidence training on table15.

### table13 Mortality

There is a weaker but real ranking signal. The main problem is rare positives:
positive rate is about 7-8%, and uncalibrated evidence scores over-predict
positive. Use class-balanced teacher construction, positive evidence quotas,
and validation calibration before judging accuracy/F1.

### table14 LOS

Plain item-presence evidence is not enough. LOS likely needs state-summary or
trajectory evidence, such as:

- Counts of diagnoses/procedures/drugs.
- ICU support/intensity proxies.
- GCS and respiratory status summaries.
- Vasopressor/ventilation/infection markers.
- Medication intensity and procedure burden.
- Last/current/min/max values where available.

For table14, the next evidence teacher should be feature-summary based, not just
top item IDs.

## Immediate Next Step

Implement table15 teacher-forced evidence training first. If it improves or
matches label-only while producing inspectable evidence, generalize to table13
with calibration. Treat table14 separately with state-summary evidence.
