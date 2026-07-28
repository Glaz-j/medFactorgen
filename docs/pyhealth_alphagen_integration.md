# PyHealth and AlphaGen Integration Design

## What PyHealth Expects

PyHealth starts from a task-oriented pipeline:

```text
BaseDataset
-> BaseTask
-> SampleDataset
-> split_by_patient / split_by_sample
-> get_dataloader
-> BaseModel subclass
-> Trainer
```

Task classes define:

```python
task_name: str
input_schema: dict[str, str]
output_schema: dict[str, str]
__call__(patient) -> list[dict]
```

Models such as `RNN`, `RETAIN`, `Transformer`, and `LogisticRegression` subclass
`pyhealth.models.BaseModel`. A PyHealth model receives a processed batch as
`forward(**batch)` and returns:

```python
{
    "loss": loss,
    "y_prob": y_prob,
    "y_true": y_true,
    "logit": logits,
}
```

`Trainer.train()` assumes ordinary supervised PyTorch training: it calls
`model(**batch)`, reads `output["loss"]`, runs `loss.backward()`, and updates
model parameters with an optimizer.

`RNN` is the common wrapper for RNN/GRU/LSTM-style methods. The recurrent cell is
selected through `rnn_type`, for example:

```python
RNN(dataset=sample_dataset, rnn_type="GRU")
RNN(dataset=sample_dataset, rnn_type="LSTM")
```

`EmbeddingModel` builds per-feature embedding/projection layers from the
`SampleDataset.input_processors`. Continuous time series are projected with a
linear layer and then consumed by the RNN/Transformer-like model.

## Why AlphaGen Is Different

Current medFactorgen AlphaGen training does:

```text
MedicalTensorData
-> MedicalAlphaCalculator
-> MseAlphaPool
-> MedicalAlphaEnv
-> MaskablePPO
-> best_pool.json
```

The data layout is AlphaGen-style:

```text
data:   (time, features, entities)
target: (time, entities)
```

This is a dataset-level symbolic search problem, not a minibatch supervised
gradient problem. Therefore AlphaGen should not be trained by PyHealth's default
`Trainer.train()` loop.

## Implemented Packaging

Use a PyHealth-compatible wrapper outside the upstream PyHealth checkout:

```text
medfactorgen/pyhealth_bridge/
  alphagen_model.py
  alphagen_trainer.py
```

This keeps upstream PyHealth clean while giving us the same user-facing workflow.

### AlphaGen Model Wrapper

Implement:

```python
class AlphaGenSymbolicModel(BaseModel):
    def fit(self, train_loader, val_loader=None):
        ...

    def forward(self, **batch):
        ...
```

Behavior:

- `__init__(dataset=sample_dataset, ...)` follows PyHealth model constructors.
- `fit(...)` collects the PyHealth dataloader into an AlphaGen tensor, runs
  MaskablePPO symbolic search, saves `best_pool.json`, and optionally fits a
  calibration layer on discovered factors.
- `forward(**batch)` evaluates the discovered formula pool on a PyHealth batch
  and returns the standard PyHealth dictionary with `loss`, `y_prob`, `y_true`,
  and `logit`.

This mirrors PyHealth's `CaliForest` pattern: fit the non-SGD model first, then
use normal PyHealth inference/evaluation interfaces.

### AlphaGen Trainer Wrapper

Implement a thin trainer only for AlphaGen:

```python
class AlphaGenTrainer:
    def train(self, train_dataloader, val_dataloader=None, ...):
        return self.model.fit(train_dataloader, val_dataloader)

    def evaluate(self, dataloader):
        return Trainer(self.model, enable_logging=False).evaluate(dataloader)
```

This preserves a PyHealth-like entry point without pretending PPO search is
ordinary minibatch backpropagation.

## Recommended First Integration Target

Start with the CV-ICU MCRD 24h landmark task rather than the current AHE hourly
task.

Reason:

- PyHealth is naturally sample-level: one sample has features and one label.
- CV-ICU MCRD is naturally sample-level:

```text
input:  first 24h ICU time series / summaries
label:  MCRD_strict_A after 24h
```

- RNN/LSTM/Transformer baselines and AlphaGen can share the same patient-level
split, same dataloaders, and same metrics.

The AHE hourly task can still be supported later, but it needs a more careful
sample design:

```text
sample = one stay-hour prediction window
input  = lag window up to current hour
label  = low MAP in next 6h
```

That is better for PyHealth baselines than the current AlphaGen tensor layout,
where `time` and `entities` are global axes.

## Proposed User-Facing Script Shape

For neural baselines:

```python
sample_dataset = build_cvicu_mcrd_pyhealth_dataset(...)
train_ds, val_ds, test_ds = split_by_patient(sample_dataset, [0.7, 0.1, 0.2])
train_loader = get_dataloader(train_ds, batch_size=128, shuffle=True)
val_loader = get_dataloader(val_ds, batch_size=128, shuffle=False)
test_loader = get_dataloader(test_ds, batch_size=128, shuffle=False)

model = RNN(dataset=sample_dataset, rnn_type="LSTM")
trainer = Trainer(model=model, device="cuda")
trainer.train(train_loader, val_loader, monitor="roc_auc")
scores = trainer.evaluate(test_loader)
```

For AlphaGen:

```python
sample_dataset = build_cvicu_mcrd_pyhealth_dataset(...)
train_ds, val_ds, test_ds = split_by_patient(sample_dataset, [0.7, 0.1, 0.2])
train_loader = get_dataloader(train_ds, batch_size=128, shuffle=False)
val_loader = get_dataloader(val_ds, batch_size=128, shuffle=False)
test_loader = get_dataloader(test_ds, batch_size=128, shuffle=False)

model = AlphaGenSymbolicModel(dataset=sample_dataset, pool_capacity=20, steps=200000)
trainer = AlphaGenTrainer(model=model, device="cuda")
trainer.train(train_loader, val_loader)
scores = trainer.evaluate(test_loader)
```

The important point is that both start from the same PyHealth sample dataset and
use the same split/evaluation machinery.

## Current eICU LOS Smoke Run

The first implemented target is PyHealth's built-in eICU length-of-stay task:

```text
LengthOfStayPredictioneICU
```

Runner:

```text
scripts/run_pyhealth_eicu_los.py
```

AlphaGen command:

```bash
conda run -n medfactorgen-pyhealth python medFactorgen/scripts/run_pyhealth_eicu_los.py \
  --model alphagen \
  --device cuda:1 \
  --dev \
  --alphagen-steps 4096 \
  --pool-capacity 10 \
  --batch-size 64 \
  --n-steps 128 \
  --ppo-batch-size 64 \
  --print-every-rollouts 1
```

This uses the full existing AlphaGen training path:

```text
MedicalTensorData
-> MedicalAlphaCalculator
-> MseAlphaPool
-> MedicalAlphaEnv
-> MaskablePPO
```

The wrapper converts PyHealth sequence token features into AlphaGen
token-presence features. For the current dev eICU LOS run:

```text
data:   (1, 1784, 889)
target: (1, 889)
```

Current AlphaGen smoke-run result:

```json
{
  "accuracy": 0.3619047619047619,
  "f1_macro": 0.07473340213278294,
  "loss": 1.6883187890052795
}
```

Output:

```text
results/pyhealth_eicu_los/alphagen/alphagen_pyhealth_LengthOfStayPredictioneICU_7_20260520072547
```

## Continuous First-24h eICU LOS Features

The token-presence bridge is useful as a PyHealth integration smoke test, but it
mostly lets AlphaGen rediscover sparse raw code indicators. To make the search
closer to clinical formula discovery, the current eICU LOS bridge also supports
first-24h continuous features:

```text
medfactorgen/pyhealth_bridge/eicu_continuous_los.py
scripts/run_pyhealth_eicu_los_continuous.py
scripts/analyze_pyhealth_eicu_los_continuous_formulas.py
```

The cohort and labels still come from PyHealth `LengthOfStayPredictioneICU`.
For the same visits, the builder reads first-24h eICU tables and creates
continuous summaries:

```text
vitalPeriodic / vitalAperiodic
lab
respiratoryCharting
intakeOutput
apacheApsVar
infusionDrug
patient demographics
```

Each variable gets summary statistics such as `mean`, `min`, `max`, `std`,
`first`, `last`, and `slope_per_hour`. The builder also adds clinical
formula-inspired features:

```text
shock index
P/F ratio
ROX index
oxygenation index
anion gap
BUN/creatinine ratio
GCS total
qSOFA-like score
SIRS-like score
NEWS2 vitals-like score
partial SOFA-like score
```

The runner has two feature profiles:

```text
--feature-profile all
--feature-profile physiology
```

`all` keeps missingness and measurement-count fields. This is predictive for LOS
because it captures charting/care intensity, but it is less like a physiological
formula. `physiology` removes `missing_*` and `*_count`, forcing AlphaGen to use
continuous values, time summaries, and formula-derived fields.

Current 200k dev-mode results:

| Profile | Features | Accuracy | F1 Macro | Loss | Best IC |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 902 | 0.5143 | 0.1709 | 1.3803 | 0.5916 |
| physiology | 410 | 0.3238 | 0.0842 | 1.6502 | 0.5062 |

The `all` run learned mostly missingness/count terms:

```text
$lab_ph_labresult_count
$missing_vp_pasystolic_last
$resp_tidal_volume_respchartvalue_count
$vp_heartrate_count
```

The `physiology` run learned more clinically shaped expressions:

```text
$lab_bun_labresult_last
Div($lab_wbc_labresult_last,$resp_plateau_pressure_respchartvalue_last)
$formula_worst_shock_index_hrmax_over_sbpmin
Div($lab_bun_labresult_max,$va_svr_last)
Sub($apache_wbc,$lab_hemoglobin_labresult_std)
$resp_peep_respchartvalue_max
```

This gives a useful split: if we optimize pure prediction, charting/missingness
belongs in the feature set; if we optimize formula discovery, it should be
filtered or penalized.

### 200k-Step AlphaGen Run

For a standard longer search round:

```bash
PYTHONUNBUFFERED=1 conda run --no-capture-output -n medfactorgen-pyhealth python -u medFactorgen/scripts/run_pyhealth_eicu_los.py \
  --model alphagen \
  --device cuda:1 \
  --dev \
  --alphagen-steps 200000 \
  --pool-capacity 10 \
  --batch-size 64 \
  --n-steps 128 \
  --ppo-batch-size 64 \
  --print-every-rollouts 50
```

Result:

```json
{
  "accuracy": 0.42857142857142855,
  "f1_macro": 0.11451612903225808,
  "loss": 1.6134600639343262
}
```

Search summary:

```text
final timesteps: 200000
best checkpoint timesteps: 150144
best IC/objective: 0.5839719772338867
pool eval count: 5826
```

Output:

```text
results/pyhealth_eicu_los/alphagen/alphagen_pyhealth_LengthOfStayPredictioneICU_7_20260520075855
```

One long-run compatibility issue appeared with torch 2.7 and SB3-Contrib 2.0:
PyTorch distribution validation can reject a large masked categorical softmax
because of tiny simplex residuals. The wrapper now disables
`torch.distributions.Distribution` validation only while `MaskablePPO.learn()`
runs. This does not alter the logits, action masks, environment, or pool update
logic.

The same runner can launch a PyHealth LSTM baseline:

```bash
conda run -n medfactorgen-pyhealth python medFactorgen/scripts/run_pyhealth_eicu_los.py \
  --model rnn \
  --device cuda:1 \
  --dev \
  --epochs 1 \
  --batch-size 64
```

Current LSTM smoke-run result:

```json
{
  "accuracy": 0.29523809523809524,
  "f1_macro": 0.07875515092009938,
  "loss": 1.8932966589927673
}
```

This run is useful as a framework integration check. It is not yet the final
leakage-safe clinical landmark task, because PyHealth's built-in
`LengthOfStayPredictioneICU` uses the original task construction.

## Implementation Notes

- Do not modify `medFactorgen/pyhealth/pyhealth` unless we intentionally want a
  local PyHealth fork.
- Put medFactorgen-specific glue in `medfactorgen/pyhealth_bridge`.
- Exporting `AlphaGenSymbolicModel` through `pyhealth.models` can be considered
  later if the API stabilizes.
- Keep `best_pool.json` as the canonical symbolic result.
- For clinical binary outcomes, add AUROC/AUPRC-oriented validation metrics and
  probability calibration; AlphaGen's current IC objective is useful for search
  but not sufficient as the final clinical evaluation interface.
