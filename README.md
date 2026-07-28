# medFactorgen

medFactorgen is a research codebase for studying LLM-based EHR prediction on
PyHealth-style ICU tasks. The project started from symbolic medical factor
generation, then moved toward sequence-native LLM classifiers and evidence-aware
adaptation methods.

The current main line is:

1. serialize structured EHR visits into compact or semantic token sequences;
2. fine-tune a small LLM classifier on PyHealth tasks such as eICU mortality,
   length of stay, and readmission;
3. select clinically relevant evidence with lightweight teacher models;
4. inject or use that evidence through prefix, dual-view, or GateRA-style
   adapter mechanisms.

## Status

The strongest current direction is evidence-conditioned sequence classification
on table15/eICU readmission. A simple evidence prefix improves the LLM baseline,
and SharedAnchor-GateRA improves ranking metrics while exposing a calibration
issue. The best current readmission result in this workspace is a validation
selected logit ensemble:

| Method | Test loss | AUROC | PRAUC | F1 |
|---|---:|---:|---:|---:|
| No evidence LLM classifier | 0.5279 | 0.8126 | 0.8453 | 0.7535 |
| L2-logistic evidence prefix | 0.5138 | 0.8225 | 0.8576 | 0.7686 |
| SharedAnchor-GateRA, scale 0.25 | 0.5208 | 0.8251 | 0.8597 | 0.7724 |
| SharedAnchor-GateRA + margin L2 | 0.5199 | 0.8249 | 0.8597 | 0.7725 |
| Logit ensemble, validation selected | 0.5076 | 0.8279 | 0.8602 | 0.7697 |

See `docs/project_status_2026-07-28.md` for a concise project snapshot.

## Repository Layout

```text
medfactorgen/   Small medical adapter package and PyHealth bridges
scripts/        Dataset export, sequence-LLM training, evidence analysis, eval
docs/           Design notes and experiment reports
configs/        Training/runtime configuration files
baselines/      Baseline notes and lightweight launch references
alphagen/       External AlphaGen checkout used by the older formula route
pyhealth/       External PyHealth checkout used for task construction
TRL/            External TRL checkout used by GRPO/RLVR experiments
third_party/    Additional external references such as QuantEvolver
```

The following directories are intentionally ignored for GitHub publication:

```text
datasets/       Raw and derived MIMIC/eICU data and caches
models/         Local model weights
results/        Experiment outputs and adapters
logs/           Runtime logs
papers/         Local PDFs and reading material
```

## Main Scripts

Sequence LLM training and evidence-aware adaptation:

```bash
python scripts/run_pyhealth_eicu_sequence_llm.py --help
```

EHRMind-style RLVR/GRPO prototype:

```bash
python scripts/run_pyhealth_ehrmind_rlvr.py --help
```

Formula-zoo legacy experiments:

```bash
python scripts/run_trl_pyhealth_formula_zoo.py --help
```

Result summarization:

```bash
python scripts/summarize_sequence_llm_runs.py results/<run_name>
```

## Data

This repository does not include MIMIC-IV or eICU data. Download access is
controlled by the original data providers. Local scripts expect data under
paths such as:

```text
../eicu/EICU 2.0
datasets/raw/mimic-iv-3.1
```

The generated caches under `datasets/cache/` are also excluded because they can
be regenerated locally and may contain derived patient-level records.

## Notes For Reproduction

This is an active research workspace rather than a polished package. The most
frequently used environment in the experiments contained:

- Python 3.12
- PyTorch
- Transformers
- PEFT
- bitsandbytes
- scikit-learn
- pandas, pyarrow, scipy, numpy, tqdm
- a local PyHealth checkout
- a local TRL checkout for GRPO/RLVR experiments

Install submodules and Python dependencies with:

```bash
git submodule update --init --recursive
git -C alphagen apply ../patches/alphagen_medical_extensions.patch
pip install -r requirements.txt
```

The external checkouts `alphagen/`, `pyhealth/`, `TRL/`, and
`third_party/QuantEvolver/` are represented as Git submodules in `.gitmodules`.
`alphagen/` has a small local patch stored in
`patches/alphagen_medical_extensions.patch`.
