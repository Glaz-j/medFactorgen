# GP Baseline and AlphaGen Integration Notes

## Task 1: GP Baseline on the Two Derived Datasets

Script:

```bash
python scripts/run_gp_baseline.py --dataset static
python scripts/run_gp_baseline.py --dataset ahe --incident-only
```

The script uses the modified `gplearn` bundled inside `alphagen/`, so no global `gplearn` install is required.

### Dataset 1: Static FEAT-like ICU Dataset

File:

```text
datasets/derived/mimiciv_static_icu_first24h.parquet
```

Default target:

```text
target_hospital_mortality
```

Input features:

- Numeric first-24h vital summaries.
- Numeric first-24h lab summaries.
- Demographics/admission one-hot features.
- Diagnosis flags are excluded by default because many are discharge-time labels rather than early prediction features.

Smoke-test command:

```bash
python scripts/run_gp_baseline.py \
  --dataset static \
  --target target_hospital_mortality \
  --train-size 5000 \
  --eval-size 10000 \
  --max-features 20 \
  --population-size 80 \
  --generations 3 \
  --tournament-size 20 \
  --seed 11
```

Smoke-test result:

```text
results/gp_baseline/static_target_hospital_mortality_seed11_20260514065619
```

Test AUROC was about `0.677` in the smoke run. This is not a final tuned result; it only confirms the pipeline trains, evaluates, and emits a formula.

Example formula:

```text
min(max(lab_first24h_calcium_total_count, lab_first24h_phosphate_mean), abs(lab_first24h_lactate_min))
```

### Dataset 2: AHE-like Hourly ICU Dataset

File:

```text
datasets/derived/mimiciv_ahe_like_hourly.parquet
```

Default target:

```text
target_low_map_next_6h
```

Input features:

- Current-hour MAP, systolic/diastolic BP, heart rate, respiration, SpO2, temperature summaries.
- Future target columns are excluded.
- With `--incident-only`, rows already showing `current_low_map == 1` are removed, so the task is closer to predicting a new future low-MAP event.

Smoke-test command:

```bash
python scripts/run_gp_baseline.py \
  --dataset ahe \
  --target target_low_map_next_6h \
  --incident-only \
  --train-size 5000 \
  --eval-size 20000 \
  --max-features 20 \
  --population-size 80 \
  --generations 3 \
  --tournament-size 20 \
  --seed 13
```

Smoke-test result:

```text
results/gp_baseline/ahe_target_low_map_next_6h_seed13_20260514065655
```

Test AUROC was about `0.708` in the smoke run.

Example formula:

```text
mul(min(map_noninvasive_mean, map_noninvasive_max), map_invasive_min)
```

The formula sign should be interpreted through the classifier's sigmoid and fitted constants/threshold behavior. For risk-style formulas, a negative relationship can still be useful; later AlphaGen runs should either allow sign flips or optimize an objective that handles direction explicitly.

## Task 2: How to Connect AlphaGen to These Datasets

Implemented bridge code:

```text
medfactorgen/alphagen_adapter.py
medfactorgen/medical_env.py
```

The bridge maps medical data into AlphaGen's expected tensor shape:

```text
(time, features, entities)
```

where:

- `time` is ICU-relative hour for AHE-like data.
- `time = 1` for static FEAT-like data.
- `entities` are ICU stays.
- Feature expressions evaluate to tensors shaped `(time, entities)`.

### AHE-like AlphaGen Mapping

Recommended first AlphaGen target:

```text
target_low_map_next_6h
```

Tensor layout:

```text
data:   (hours + backtrack, features, stays)
target: (hours, stays)
```

This is a close analogue of stock alpha mining:

```text
stock days       -> ICU-relative hours
stocks           -> ICU stays
stock factors    -> medical factor formulas
future return    -> future low-MAP event
IC by day        -> cross-stay correlation by hour
```

Current smoke test:

```python
from pathlib import Path
from medfactorgen.alphagen_adapter import MedicalTensorData, MedicalAlphaCalculator
from alphagen.data.expression import Feature, Mean, Delta

data = MedicalTensorData.from_ahe_parquet(
    Path("datasets/derived/mimiciv_ahe_like_hourly.parquet"),
    max_entities=500,
    max_backtrack=10,
)
calc = MedicalAlphaCalculator(data)
F = data.feature_enum

calc.calc_single_IC_ret(Feature(F.MAP_MEAN))
calc.calc_single_IC_ret(Mean(Feature(F.MAP_MEAN), 5))
calc.calc_single_IC_ret(Delta(Feature(F.MAP_MEAN), 5))
```

This works end to end.

### Static AlphaGen Mapping

Static data can be represented as:

```text
data:   (1, features, stays)
target: (1, stays)
```

This supports unary and binary formulas, but rolling operators are not meaningful because there is no time axis. For static tasks, AlphaGen should run with a restricted operator set:

```text
Abs, Log, Add, Sub, Mul, Div, Greater, Less
```

or we should treat static GP/FEAT-like modeling as a baseline while using AlphaGen mainly on AHE-like time series.

### Why a Custom Medical Env Wrapper Is Needed

Original AlphaGen's `AlphaEnvWrapper` hard-codes the stock `FeatureType` enum from qlib. Medical datasets have dynamic feature names, so `medfactorgen/medical_env.py` provides `MedicalAlphaEnvWrapper`, which accepts a dataset-specific `feature_enum`.

Smoke-tested path:

```text
MedicalTensorData
-> MedicalAlphaCalculator
-> MseAlphaPool
-> MedicalAlphaEnv
-> Feature token
-> pool reward
```

### Remaining Work Before Full AlphaGen Training

1. Define the reward.
   - Current bridge uses AlphaGen's IC objective, i.e. cross-stay Pearson correlation per hour.
   - For binary clinical events, we should compare IC, AUROC/AUPRC-like rewards, and signed/absolute IC.

2. Tune feature space.
   - AHE should start with around 8-20 stable variables.
   - Static should restrict operators or stay GP-only initially.

3. Train MaskablePPO.
   - Use `MedicalAlphaEnv` instead of stock `AlphaEnv`.
   - Reuse AlphaGen's `MseAlphaPool` or add a binary-classification pool objective.

4. Validate generalization.
   - Split by ICU stay/patient.
   - Later use eICU as external validation if the feature mapping is aligned.

