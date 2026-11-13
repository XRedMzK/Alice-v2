# Installation

## CPU reference

Use Python 3.12+ and a new environment:

```bash
git clone https://github.com/XRedMzK/Alice-v2.git
cd Alice-v2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python -m pytest -q
python -m alice smoke
```

Windows activation: `.venv\Scripts\Activate.ps1` in PowerShell. Commands in the
README use a POSIX shell. For basic use, `python -m pip install -e .` omits the
development tools. `requirements.txt` installs this same local package.

The package contains source only. Instantiating a model creates random weights;
there is no implicit download of a trained model, tokenizer or input documents.

## Optional CUDA

Install a compatible PyTorch CUDA build using the
[official PyTorch selector](https://pytorch.org/get-started/locally/), with a driver
and toolkit supported by that build. The portable backend can also run Torch
operations on CUDA, but is designed for correctness and small tests.

`python -m pip install -e '.[cuda]'` enables the FLA integration pinned to the
upstream revision recorded in `pyproject.toml`. It requires Git, compatible CUDA,
Triton and FLA dependencies. Inspect the upstream
[FLA installation guidance](https://github.com/fla-org/flash-linear-attention#installation)
before installation; the optional extra may compile kernels. It is separate
from the CPU reference gate and has no universal GPU compatibility guarantee.
Do not install it merely to run CPU examples.

Use `backend="reference"` for explicit portable execution. Use `backend="fla"`
only with a supported GPU stack and after independent numerical checks. No
system driver, power setting or compiler configuration is changed by Alice.

## Optional telemetry

`python -m pip install -e '.[telemetry]'` adds the NVML Python binding. It requires
an accessible NVIDIA driver/NVML library to collect physical-GPU measurements.
Resource monitoring never changes the device power limit. CPU tests use mocks
and do not require a GPU.

## Artifacts supplied by the caller

`alice generate` requires a compatible model config, learned tokenizer plus its
sidecar, and a pure tensor model `state_dict`. They are not included here.
Full optimizer checkpoints use the training API instead. Do not load unknown
artifacts: restricted deserialization reduces pickle execution risk but does
not make malformed files harmless or bound their resource consumption.
