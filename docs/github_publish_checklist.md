# GitHub Publish Checklist

Use this checklist before creating the public or private GitHub repository.

## Keep Out Of Git

These paths are ignored by `.gitignore` and should not be committed:

- `datasets/`
- `models/`
- `results/`
- `logs/`
- `papers/`
- `wandb/`
- checkpoint/model binary files such as `*.safetensors`, `*.bin`, `*.pt`

## External Code

The workspace contains nested Git checkouts and `.gitmodules` now records them
as submodules:

| Path | Upstream | Local state |
|---|---|---|
| `alphagen/` | `https://github.com/ICT-FinD-Lab/alphagen.git` | has local changes |
| `pyhealth/` | `https://github.com/sunlabuiuc/PyHealth.git` | clean checkout |
| `TRL/` | `https://github.com/huggingface/trl.git` | clean checkout, behind upstream |
| `third_party/QuantEvolver/` | `https://github.com/QuantLLM/QuantEvolver.git` | clean checkout |

Recommended publication route:

- commit `alphagen/`, `pyhealth/`, `TRL/`, and `third_party/QuantEvolver/` as
  submodule gitlinks;
- commit `.gitmodules`;
- commit `patches/alphagen_medical_extensions.patch` for the local AlphaGen
  changes;
- avoid vendoring third-party code unless you also audit licenses/notices.

## Sanity Commands

From project root:

```bash
git status --short
git check-ignore -v datasets models results logs papers
git add --dry-run .
```

Review the dry-run output carefully. It should not include patient-level data,
model weights, adapters, checkpoints, logs, or local PDFs.

## Minimal Public README Claims

Safe claims:

- sequence-native LLM classifiers for PyHealth EHR tasks;
- evidence prefix and evidence-conditioned adapter experiments;
- SharedAnchor-GateRA improves ranking metrics on table15 but needs calibration;
- raw data and model weights are not included.

Avoid overclaiming:

- do not present self-selection as solved;
- do not claim broad cross-task superiority yet;
- do not include any patient examples or derived rows from local caches.
