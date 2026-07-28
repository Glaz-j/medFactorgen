# Project Status Snapshot: 2026-07-28

This note summarizes the current medFactorgen workspace before GitHub
publication.

## Location

Main project:

```text
/home/data_extra/mimic_eicu/mimic eicu/medFactorgen
```

Reference repository:

```text
/home/data_extra/mimic_eicu/mimic eicu/EHRMind
```

`EHRMind` is currently a downloaded reference implementation based on VeRL. The
main experimental code and results are still in `medFactorgen`.

## Current Research Direction

The project began with symbolic formula/factor generation for EHR prediction.
That route is implemented and reproducible, but recent experiments showed that
formula family collapse and variable selection make it hard to match stronger
sequence models on all tasks.

The current main direction is sequence-native LLM classification:

1. serialize structured EHR visits into compact or semantic sequences;
2. train a Qwen3-1.7B sequence classifier with LoRA/4-bit loading;
3. use lightweight evidence teachers to identify high-signal clinical codes;
4. inject evidence through text prefixes, dual-view fusion, or GateRA-style
   internal adaptation.

## Tasks

Implemented task specs in `scripts/run_pyhealth_eicu_sequence_llm.py`:

| Table | Dataset | Task |
|---|---|---|
| table11 | MIMIC-IV | length-of-stay class prediction |
| table13 | eICU | mortality prediction |
| table14 | eICU | length-of-stay class prediction |
| table15 | eICU | readmission prediction |

Most architecture work has focused on table15/readmission because it gave the
clearest signal and fastest iteration cycle.

## Important Results

Table15/eICU readmission:

| Method | Test loss | AUROC | PRAUC | F1 | Notes |
|---|---:|---:|---:|---:|---|
| No evidence LLM classifier | 0.5279 | 0.8126 | 0.8453 | 0.7535 | semantic sequence classifier |
| L2-logistic evidence prefix | 0.5138 | 0.8225 | 0.8576 | 0.7686 | strongest simple supervised evidence baseline |
| SharedAnchor-GateRA, scale 0.5 | 0.5206 | 0.8249 | 0.8597 | 0.7710 | better ranking, worse calibration |
| SharedAnchor-GateRA, scale 0.25 | 0.5208 | 0.8251 | 0.8597 | 0.7724 | best raw AUROC among SharedAnchor variants |
| SharedAnchor-GateRA + margin L2 1e-4 | 0.5199 | 0.8249 | 0.8597 | 0.7725 | tiny calibration improvement |
| SelfAnchor-TeacherWarm | 0.5293 | 0.8195 | 0.8514 | 0.7672 | self-selection from all candidates was unstable |
| SelfAnchor-Hybrid | 0.5204 | 0.8238 | 0.8593 | 0.7738 | good F1, did not beat SharedAnchor ranking |
| Validation-selected logit ensemble | 0.5076 | 0.8279 | 0.8602 | 0.7697 | strongest current table15 number |

SharedAnchor affine-calibrated losses are around 0.507-0.509, which suggests
that the ranking gains are real and that the raw loss problem is largely logit
calibration.

Other task anchors:

| Task | Current sequence LLM anchor | Main issue |
|---|---|---|
| table13 mortality | AUROC around 0.688 for the 16k semantic label-only run | class imbalance; threshold/F1 collapse |
| table14 eICU LOS | loss around 1.716, macro AUROC around 0.701 | multiclass difficulty; formula route weak |
| table11 MIMIC-IV LOS | loss around 1.745, macro AUROC around 0.777 | promising but not yet optimized |

## Negative Results And Lessons

- Formula-zoo experiments are useful but not yet strong enough as the main
  method. Column selection and formula-family repetition remain difficult.
- Fully free evidence self-selection is not stable enough. Teacher-selected
  evidence still provides a valuable anchor.
- SharedAnchor-GateRA improves ranking metrics but over-scales logits. Training
  time calibration or an explicit calibration head may be needed.
- Late logit ensemble is strong but looks like post-processing, so it is better
  used as an upper-bound/diagnostic rather than the final method story.

## Current Hypothesis

The most promising publishable story is not "evidence prompt engineering" but
"evidence-conditioned focus control": a lightweight evidence teacher or selector
identifies clinically meaningful anchors, and a small adapter/controller uses
those anchors to modulate the LLM's internal computation while preserving full
EHR context.

The current best structural candidate is SharedAnchor-GateRA. The next step is
to make it better calibrated and less dependent on post-hoc affine correction.

## Recommended Next Experiments

1. Stronger calibration for SharedAnchor:
   - try `sequence-logit-margin-l2=0.0005` and `0.001`;
   - consider label smoothing or a trainable temperature/affine calibration
     head.
2. Residual evidence selection:
   - keep teacher-selected evidence as the low-entropy anchor;
   - allow only a small residual selector to add extra candidate anchors.
3. Cross-task validation:
   - port the strongest table15 setup to table13/table14/table11;
   - avoid claiming a general method until at least two tasks improve.
4. Repository hygiene:
   - decide whether `alphagen/`, `pyhealth/`, and `TRL/` should be submodules,
     vendored code, or external dependencies;
   - keep `datasets/`, `models/`, `results/`, `logs/`, and local PDFs out of
     GitHub.

