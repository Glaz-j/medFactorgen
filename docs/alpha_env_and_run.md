# AlphaGen Medical Environment and Smoke Run

## Conda Environment

Environment name:

```bash
medfactorgen-alpha
```

Created with:

```bash
conda create -y --name medfactorgen-alpha --clone base
conda run -n medfactorgen-alpha python -m pip install -U "importlib-metadata>=4.8"
conda run -n medfactorgen-alpha python -m pip install --force-reinstall --no-cache-dir "numpy==1.21.0"
```

The clone avoids downloading a fresh PyTorch/SB3 stack. The two pip commands fix the cloned environment's Gymnasium entry-point compatibility and align NumPy with the working base environment.

Verified versions:

```text
numpy 1.21.0
scipy 1.10.1
pandas 1.1.3
pyarrow 12.0.1
scikit-learn 1.3.2
torch 1.13.1+cu117
stable-baselines3 2.0.0
sb3-contrib 2.0.0
gymnasium 0.28.1
importlib-metadata 8.5.0
```

## Training Script

Script:

```text
scripts/train_alphagen_medical.py
```

It runs:

```text
MedicalTensorData
-> MedicalAlphaCalculator
-> MseAlphaPool
-> MedicalAlphaEnv
-> sb3_contrib MaskablePPO
```

## Successful Smoke Run

Command:

```bash
conda run -n medfactorgen-alpha python scripts/train_alphagen_medical.py \
  --dataset ahe \
  --steps 4096 \
  --seed 6 \
  --max-entities 300 \
  --pool-capacity 5 \
  --n-steps 128 \
  --batch-size 64 \
  --d-model 64 \
  --lstm-layers 1 \
  --device cpu
```

Output directory:

```text
results/alphagen_medical/ahe_6_20260515061350
```

Summary:

```text
dataset: AHE-like hourly MIMIC-IV
data shape: (59, 10, 300)
target shape: (49, 300)
timesteps: 4096
evaluated expressions: 103
pool size: 5
best_ic_ret: 0.419746
```

Final pool:

```text
-0.088017  Div(Mean(Sub(Mul(Sub(-2.0,Sub($map_invasive_mean,-0.5)),10.0),-2.0),10d),-0.5)
 0.090758  Abs(Mul(Div(-10.0,$map_noninvasive_mean),30.0))
 0.129426  Div(1.0,$map_mean)
-0.090758  Max(Div(-0.5,Mul($map_noninvasive_mean,Greater(Div(-0.01,$map_mean),30.0))),1d)
-0.050489  $map_min
```

Saved files:

```text
final_pool.json
latest_pool.json
metadata.json
model.zip
```

## Notes

- A 512-step run completed PPO training but did not sample any valid stop/evaluate action, leaving the pool empty. For this environment, 4096 steps was enough for a useful smoke test.
- This run is intentionally tiny and should not be interpreted as a stable scientific result.
- The current objective is AlphaGen-style mean cross-stay IC over time. For clinical binary outcomes, future work should compare this with AUROC/AUPRC-oriented rewards or signed/absolute IC variants.

