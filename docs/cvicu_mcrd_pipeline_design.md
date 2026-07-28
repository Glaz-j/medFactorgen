# CV-ICU MCRD Main Pipeline Design

## Goal

Build a manuscript-grade data pipeline for a 24-hour landmark prediction task:

```text
X from ICU hour 0-24
-> major cardiorespiratory-renal deterioration after ICU hour 24
```

The main product is an interpretable formulaic cardiovascular ICU risk score,
temporarily named `CV-ICU AlphaScore`, developed in MIMIC-IV and externally
validated in eICU.

## Pipeline Versions

Use explicit versions so the protocol can be frozen before model fitting.

| Version | Purpose | Primary use |
| --- | --- | --- |
| `v0_stats` | Fast cohort/outcome feasibility checks | Design screening only |
| `v1_strict_a` | Death + prolonged invasive ventilation + severe AKI/RRT + vasopressor dependence | First manuscript-grade main outcome |
| `v2_resp_b` | `v1_strict_a` plus persistent respiratory failure/PF ratio burden | Sensitivity or upgraded main outcome |
| `v3_dynamic` | Rolling prediction after each ICU day/hour | Follow-up experiment |

The first-pass report in `实验日志/medFactorgen/每日日志/5/mimic_cv_stats_report.md`
corresponds to `v0_stats` and supports moving to `v1_strict_a`.

## Directory Layout

Recommended output root:

```text
datasets/derived/cvicu_mcrd/
  v1_strict_a/
    mimic/
      cohort.parquet
      hourly_0_24.parquet
      features_0_24.parquet
      outcomes_after24.parquet
      model_static.parquet
      model_hourly_tensor.pt
      split_patient_level.parquet
      cohort_counts.json
      data_quality_report.md
    eicu/
      cohort.parquet
      hourly_0_24.parquet
      features_0_24.parquet
      outcomes_after24.parquet
      model_static.parquet
      model_hourly_tensor.pt
      cohort_counts.json
      data_quality_report.md
    specs/
      cohort_spec.yml
      outcome_spec.yml
      variable_map.yml
      mimic_item_map.yml
      eicu_item_map.yml
```

## Script Layout

Recommended implementation modules:

```text
medfactorgen/cvicu/
  __init__.py
  specs.py
  cohort.py
  mimic_extract.py
  eicu_extract.py
  feature_builders.py
  outcomes.py
  sofa.py
  tensors.py
  quality.py

scripts/
  build_cvicu_mcrd_mimic.py
  build_cvicu_mcrd_eicu.py
  build_cvicu_mcrd_tensors.py
  evaluate_cvicu_baselines.py
  train_cvicu_alphagen.py
```

Keep MIMIC/eICU extraction separate, then force them into the same canonical
schema before modeling.

## Cohort Definition

### MIMIC-IV Development Cohort

Unit of analysis: first ICU stay per `subject_id`.

Inclusion:

- `anchor_age >= 18`.
- First ICU stay only.
- ICU length of stay at least 24 hours.
- Patient is alive and still in ICU at landmark time `intime + 24h`.
- Cardiovascular ICU cohort flag is true.

Cardiovascular ICU flag is true if any of the following are present:

- AMI/CAD/ACS diagnosis.
- Heart failure diagnosis.
- Cardiogenic shock diagnosis.
- Cardiac arrest diagnosis.
- Aortic disease diagnosis.

For `v1_strict_a`, use the diagnosis-based flag above as the primary public
cohort definition so it matches the first-pass MIMIC statistics. Save cardiac or
great-vessel procedure flags and cardiac/cardiovascular ICU care-unit flags as
supportive descriptors and sensitivity-analysis labels, not as default inclusion
criteria until their code lists are manually audited.

Diagnosis/procedure codes are allowed for cohort construction and subgroup
labels, but not as primary formula-search input variables.

### eICU External Validation Cohort

Unit of analysis: first ICU unit stay per patient, preferably using
`uniquepid`/`patienthealthsystemstayid`.

Inclusion:

- Adult age. Handle eICU age strings such as `> 89` explicitly.
- Unit length of stay at least 24 hours.
- Patient alive and still in ICU at unit minute 1440.
- Cardiovascular ICU cohort flag from `apacheadmissiondx`, `admissionDx`,
  `diagnosis`, `treatment`, and ICU type where available.

eICU should not be used for formula discovery in the main analysis. Use it as
external validation only.

### Aortic Dissection Subgroups

Use two nested labels:

- `aortic_disease_broad`: aortic aneurysm/dissection/disease codes.
- `aortic_dissection_strict`: codes or diagnosis strings explicitly indicating
  aortic dissection.

The strict subgroup is for transfer/sanity-check analysis, not the main public
training cohort.

## Time Windows

Define all times relative to ICU admission.

| Window | Meaning | Used for |
| --- | --- | --- |
| `0 <= t < 24h` | Landmark input window | Features and formula search |
| `t >= 24h` | Future window | Outcomes only |
| `0 <= t <= discharge` | Administrative context | LOS and censoring |

Never use post-24h measurements as model input.

## Primary Outcome: MCRD Strict A

Primary outcome:

```text
MCRD_strict_A =
  death_after_24h
  OR invasive_mv_ge_72h_after_24h
  OR severe_aki_or_rrt_after_24h
  OR vasopressor_ge_24h_after_24h
```

Recommended component definitions:

| Component | Definition |
| --- | --- |
| Death after 24h | ICU or hospital death occurring after `intime + 24h` |
| Prolonged invasive MV | Cumulative invasive mechanical ventilation exposure after 24h >= 72h; sensitivity: >= 48h |
| Severe AKI/RRT | `v1_strict_a`: RRT/CRRT after 24h OR post-24h creatinine >= 2x the first-24h minimum creatinine and >= 1.5 mg/dL. Manuscript-grade field: KDIGO stage 2/3 after 24h using creatinine baseline plus urine output. |
| Vasopressor dependence | Vasopressor use after 24h for >= 24 cumulative hours; secondary definition: NE-equivalent dose escalation after landmark |

### Severe AKI Implementation Plan

Save separate AKI fields instead of collapsing everything too early:

| Field | Definition | Role |
| --- | --- | --- |
| `severe_aki_creatinine_v1` | post-24h creatinine max >= `2 * min_creatinine_0_24h` and post-24h creatinine max >= 1.5 mg/dL | First reproducible proxy |
| `rrt_after_24h` | any RRT, CRRT, hemodialysis, CVVH/CVVHD/CVVHDF, SCUF, or peritoneal dialysis after landmark | Always counted as severe AKI/RRT |
| `severe_aki_or_rrt_v1` | `severe_aki_creatinine_v1 OR rrt_after_24h` | `v1_strict_a` primary component |
| `kdigo_creatinine_stage_after24` | KDIGO creatinine stage after 24h using the best available baseline rule | Manuscript-grade refinement |
| `kdigo_urine_stage_after24` | KDIGO urine-output stage after 24h using ml/kg/h windows | Manuscript-grade refinement |
| `severe_aki_kdigo_v2` | KDIGO creatinine stage 2/3 OR urine-output stage 2/3 OR RRT after 24h | Sensitivity analysis or `v2` upgrade |

KDIGO baseline priority:

1. Pre-ICU or pre-hospital baseline creatinine if available in the admission.
2. Lowest creatinine before the 24h landmark.
3. Lowest creatinine in the first 24h, used only when earlier baseline is not
   available and clearly labeled as a landmark baseline proxy.

Urine-output KDIGO rules should be implemented once hourly urine and weight are
stable:

- Stage 2: urine output < 0.5 mL/kg/h for at least 12 hours.
- Stage 3: urine output < 0.3 mL/kg/h for at least 24 hours, anuria for at
  least 12 hours, or RRT.

The main `v1_strict_a` analysis may use `severe_aki_or_rrt_v1`, but reports
must state that it is a creatinine/RRT proxy and include KDIGO urine-output
sensitivity once available.

Secondary outcomes:

- Each individual MCRD component.
- ICU LOS >= 7 days.
- ICU LOS > development-cohort P75.
- Hospital LOS.
- MCRD with LOS, for resource-use sensitivity only.

`persistent_respiratory_failure` should be added in `v2_resp_b` after PF ratio
and ventilator support extraction are stable.

## Feature Families

Only keep variables that can be mapped in both MIMIC-IV and eICU, plus a small
number of MIMIC-only variables for sensitivity analysis.

### Demographics

- Age.
- Sex.
- Weight or BMI when available.

### Vital Signs

- Heart rate.
- SBP, DBP, MAP.
- Respiratory rate.
- Temperature.
- SpO2.

### Blood Gas and Oxygenation

- PaO2.
- PaCO2.
- pH.
- FiO2.
- PaO2/FiO2.
- Bicarbonate.
- Lactate.

### Respiratory Support

- Invasive ventilation status.
- Noninvasive ventilation status.
- PEEP.
- Tidal volume.
- Set/total ventilator respiratory rate.
- Ventilation mode as an optional categorical feature.

### Circulation Support

- Any vasopressor/inotrope use.
- Norepinephrine-equivalent dose.
- Norepinephrine, epinephrine, dopamine, dobutamine, phenylephrine,
  vasopressin, milrinone.

### Kidney and Fluid

- Creatinine.
- BUN.
- Urine output.
- Fluid input.
- Fluid output.
- Fluid balance.
- RRT/CRRT status.

### Hematology, Coagulation, Liver, Inflammation

- WBC.
- Hemoglobin/hematocrit.
- Platelets.
- INR/PT/PTT.
- Bilirubin.

### Electrolytes and Metabolism

- Sodium.
- Potassium.
- Chloride.
- Glucose.

## Canonical Hourly Schema

Both databases should be converted to the same long hourly schema:

```text
stay_id
subject_or_patient_id
database
hour
feature_name
value
source_table
source_item
```

Then pivot to wide hourly form:

```text
stay_id, hour,
heart_rate, map, sbp, dbp, rr, temperature, spo2,
pao2, paco2, ph, fio2, pf_ratio, lactate, bicarbonate,
peep, tidal_volume, vent_rr, invasive_vent,
creatinine, bun, urine_output, fluid_input, fluid_output, fluid_balance,
vasopressor_any, ne_equivalent,
wbc, hemoglobin, platelet, inr, ptt, bilirubin,
sodium, potassium, chloride, glucose
```

Use hourly aggregation rules:

- Continuous vitals: mean/min/max within each hour.
- Labs: most recent value carried only within clinically reasonable limits for
  model features; raw observed summaries should also be saved.
- Drugs: hourly dose/rate and binary exposure.
- Ventilation: hourly binary status plus settings.
- Urine/fluid: hourly sums.

## First-24h Feature Summary

For each continuous feature, generate:

- `first`, `last`.
- `mean`, `min`, `max`, `std`.
- `delta = last - first`.
- `slope`.
- `burden_low` or `burden_high` for clinically meaningful thresholds.
- `observed_count`.

Examples:

- `map_mean`, `map_min`, `map_slope`, `map_burden_lt65`.
- `lactate_max`, `lactate_last`, `lactate_delta`, `lactate_burden_gt2`.
- `pf_ratio_min`, `fio2_mean`, `peep_max`.
- `ne_equivalent_max`, `vasopressor_hours`.
- `creatinine_delta`, `urine_ml_per_kg_h_min`.

Do not let formula search use diagnosis labels or post-24h outcomes.

## AlphaGen Modeling Dataset

Create two modeling artifacts:

### Static Baseline Table

```text
model_static.parquet
```

One row per stay:

- IDs and split columns.
- Cohort/subgroup labels.
- First-24h feature summaries.
- Baseline severity scores.
- Outcomes.

This supports logistic regression, LASSO, RF, XGBoost/LightGBM, GP, AutoScore,
and calibration/decision-curve analysis.

### Landmark Tensor

```text
model_hourly_tensor.pt
```

Tensor shape:

```text
data:   (24 hours, features, stays)
target: (stays,)
```

This needs a new `LandmarkAlphaCalculator` that evaluates each expression at the
landmark time, rather than averaging IC over every hour:

```text
expression(data)[hour 23, stay] -> target[stay]
```

This is a better fit for the 24h landmark task than the existing AHE-style
calculator, which optimizes a target at every hour.

## Baselines

Clinical severity scores:

- SOFA.
- Respiratory SOFA.
- Cardiovascular SOFA.
- Renal SOFA.
- SOFA burden and slope where hourly components are available.
- OASIS, SAPS-II, APS-III, LODS when implemented from MIMIC code concepts.
- eICU APACHE variables for external validation context.

Machine learning baselines:

- Logistic regression.
- LASSO/Elastic Net.
- Random Forest.
- XGBoost or LightGBM.
- Optional GRU/TCN/Transformer after the tabular pipeline is stable.

Formulaic baselines:

- GP symbolic classifier.
- AlphaGen formula pool.
- AlphaScore ensemble from selected formulas.

## Splitting

MIMIC-IV:

```text
70% train
15% validation
15% internal test
```

Rules:

- Split at patient level, not ICU-stay level.
- Stratify by MCRD if practical.
- Freeze split file before formula discovery.

eICU:

- External validation only.
- Optionally report hospital-level or ICU-type subgroup validation.

## Evaluation

Primary:

- AUROC.
- AUPRC.

Calibration:

- Brier score.
- Calibration intercept.
- Calibration slope.
- Calibration plot.

Clinical utility:

- Decision curve analysis.
- Sensitivity, specificity, PPV, NPV at top 10%, 20%, and 30% predicted risk.

Subgroups:

- AMI/CAD/ACS.
- Heart failure/cardiogenic shock.
- Cardiac arrest.
- Aortic disease.
- Strict aortic dissection.
- Cardiac/great-vessel postoperative ICU.
- Age and sex.
- Mechanically ventilated vs not at landmark.
- High vs low SOFA.

## Data Quality Checks

Every pipeline run should emit `data_quality_report.md` with:

- Cohort counts after each inclusion/exclusion step.
- Event prevalence for all outcome components.
- Missingness for each feature family.
- eICU-to-MIMIC feature mapping coverage.
- Implausible value filter counts.
- Landmark leakage checks.
- Component timing checks.
- AD subgroup counts.

Minimum sanity checks:

- No included stay has ICU discharge before 24h.
- No included death occurs before or at the 24h landmark.
- No feature timestamp is after 24h.
- No outcome timestamp is before 24h.
- Same patient cannot appear in multiple MIMIC split partitions.

## Implementation Order

1. Freeze `cohort_spec.yml` and `outcome_spec.yml` for `v1_strict_a`.
2. Implement MIMIC cohort and outcome tables.
3. Implement MIMIC first-24h canonical hourly features.
4. Generate `model_static.parquet` and patient-level split.
5. Run baseline logistic/LASSO/XGBoost and report AUROC/AUPRC/calibration.
6. Add `LandmarkAlphaCalculator` and run AlphaGen on the same split.
7. Implement eICU adapter into the same canonical schema.
8. Validate the frozen MIMIC-trained score on eICU.
9. Add AD subgroup and private postoperative AD transfer validation.
10. Upgrade to `v2_resp_b` after persistent respiratory failure is stable.

## Current MIMIC Implementation

Initial MIMIC builder:

```bash
python scripts/build_cvicu_mcrd_mimic.py
```

Useful smoke commands:

```bash
python scripts/build_cvicu_mcrd_mimic.py \
  --cohort-only \
  --max-stays 200 \
  --out-dir datasets/derived/cvicu_mcrd/v1_strict_a/mimic_smoke

python scripts/build_cvicu_mcrd_mimic.py \
  --max-stays 10 \
  --skip-chartevents \
  --out-dir datasets/derived/cvicu_mcrd/v1_strict_a/mimic_smoke_full2
```

Implemented outputs:

- `cohort.parquet`.
- `lab_summaries.parquet`.
- `hourly_0_24.parquet` when `--skip-chartevents` is not used.
- `features_0_24.parquet`, with post-24h columns excluded.
- `outcomes_after24.parquet`, with AKI fields split into v1 proxy and KDIGO
  creatinine-stage fields.
- `model_static.parquet`, containing features plus outcomes for downstream
  model scripts. Downstream feature loaders must use `features_0_24.parquet` or
  explicitly exclude outcome columns.
- `split_patient_level.parquet`.
- `data_quality_report.md`.

## Key Design Decisions

- Keep ICU LOS out of the primary composite outcome.
- Treat aortic dissection as transfer/subgroup validation, not the main public
  training task.
- Use diagnosis and procedure codes for cohort/subgroup definition, not as main
  formula-search features.
- Prioritize cross-database variables over highly specific MIMIC-only signals.
- Make `v1_strict_a` intentionally conservative; add respiratory failure and
  richer KDIGO logic in `v2_resp_b`.
