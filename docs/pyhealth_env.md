# PyHealth GPU Environment

Environment name:

```bash
medfactorgen-pyhealth
```

Purpose:

```text
PyHealth-based reproduction framework for medFactorgen clinical prediction baselines.
```

PyHealth source checkout:

```text
medFactorgen/pyhealth
```

Editable installation:

```text
/home/data_extra/mimic_eicu/mimic eicu/medFactorgen/pyhealth
```

Core versions verified on 2026-05-20:

```text
Python: 3.12.13
PyHealth package: 2.0.1
PyHealth import version: 2.0.0
PyTorch: 2.7.1+cu118
Torch CUDA runtime: 11.8
TorchVision: 0.22.1+cu118
GPU: NVIDIA A30
GPU count visible to PyTorch: 4
```

Activation:

```bash
conda activate medfactorgen-pyhealth
```

GPU verification command:

```bash
conda run -n medfactorgen-pyhealth python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(2048,2048,device='cuda'); y=x@x.T; torch.cuda.synchronize(); print(y.shape, y.device)"
```

Last verified result:

```text
torch 2.7.1+cu118
torch_cuda 11.8
cuda_available True
device_count 4
device0 NVIDIA A30
gpu_matmul_ok (2048, 2048) cuda:0
```

Notes:

- The machine driver reports CUDA 11.8 through `nvidia-smi`.
- `nvcc` is not on `PATH`, but PyTorch uses packaged CUDA 11.8 runtime wheels, so local CUDA toolkit compilation is not required for ordinary PyHealth training.
- The environment was cloned from the existing PyHealth CUDA environment, then PyHealth was reinstalled editable from `medFactorgen/pyhealth`.
