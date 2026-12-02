# Alice V2

**Experimental Modular Language Model**

**English** | [Русский](README.ru.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-28a745.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](pyproject.toml)
[![CPU tests](https://github.com/XRedMzK/Alice-v2/actions/workflows/tests.yml/badge.svg)](https://github.com/XRedMzK/Alice-v2/actions/workflows/tests.yml)

An experimental local language-model architecture combining recurrent attention,
grouped attention and modular neural memory research.

This is a **source-code release**. No trained weights or learned tokenizer assets
are included. The quick start runs a tiny randomly initialized CPU model; its
output does not demonstrate language understanding or conversational ability.

[Quick start](#quick-start) · [Architecture](#architecture) · [Memory](#memory-system) ·
[Documentation](docs/API.md) · [Research results M6.9–M9](research/m6_9-m9/README.md) ·
[Contributing](CONTRIBUTING.md)

## Features

- Native PyTorch decoder combining Kimi Delta Attention (KDA) and grouped-query
  attention (GQA), with SwiGLU, RMSNorm and Block Attention Residuals.
- Portable, differentiable CPU reference backend; optional FLA CUDA integration.
- Bounded autoregressive generation with EOS/STOP handling, sampling,
  cancellation, explicit valid-token IDs and a caller-supplied tokenizer interface.
- Generic finite CLM training: document-local batches, AdamW, warmup, clipping,
  gradient accumulation, optional BF16, atomic checkpoint and full-state resume.
- Separate experimental gated Bridge, associative memory and event-authorized
  fast memory, with owner scopes and versioned compatibility contracts.
- CPU tests using newly authored artificial fixtures. No pretrained resources
  or external inference services are needed.

## Architecture

The default configuration describes **137,942,672 parameters**, 16 decoder layers,
a hidden width of 768, **12 KDA + 4 GQA** layers and a 32,768-entry vocabulary.
Parameter counts are checked against the actual model on PyTorch's meta device.

```mermaid
flowchart LR
    T[Input token IDs] --> E[Embedding]
    E --> D
    subgraph D[16 decoder layers]
        R[RMSNorm and Block Attention Residuals]
        R --> A[KDA ×12 / GQA ×4]
        A --> S[SwiGLU and RMSNorm]
        S --> R
    end
    D --> N[Final normalization]
    N --> H[Tied language modeling head]
    M[Experimental W_mem / W_fast] --> B[Experimental gated W_bridge]
    B -. authorized deltas at hooks 4 and 10 .-> D
```

The diagram's loop represents depth-source mixing, not an additional token
recurrence. KDA maintains its own recurrent state within each forward pass.
Bridge hooks use zero-based layer indices. The Core's parameters remain
independent from Bridge and memory parameters.

Alice integrates established algorithms; it does not claim their invention.
Adapted FLA reference code retains its MIT attribution. See
[architecture](docs/ARCHITECTURE.md), [notices](NOTICE.md) and
[third-party licenses](THIRD_PARTY_LICENSES.md).

## Installation

Python 3.12 or newer is required. For the CPU reference path:

```bash
git clone https://github.com/XRedMzK/Alice-v2.git
cd Alice-v2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

The second install reuses the compatible CPU Torch already installed. For CUDA,
choose a matching official PyTorch build and see
[installation details](docs/INSTALLATION.md). CUDA kernels are optional and are
not covered by the CPU CI gate. Nothing downloads model weights automatically.

## Quick start

Inspect the full profile without allocating model weights, then run the small
CPU fixture:

```bash
alice info
alice smoke
python examples/minimal_core.py
```

Or import the model directly:

```python
import torch
from alice.native import AliceNativeCore, NativeConfig

config = NativeConfig(
    vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=4, num_attention_heads=2,
    num_key_value_heads=1, head_dim=16, backend="reference",
    max_position_embeddings=64, block_size=4, bridge_layers=(1, 3),
)
model = AliceNativeCore(config).eval()  # random weights
with torch.inference_mode():
    logits = model(torch.tensor([[1, 11, 12]], dtype=torch.long))
print(logits.shape)  # torch.Size([1, 3, 64])
```

A normal `AliceNativeCore(NativeConfig())` allocates the full default model.
The small example deliberately uses a different configuration for inexpensive
testing.

Use `python -m alice --help` for the CLI. The `generate` command accepts your own
compatible configuration, tokenizer and pure tensor `state_dict`; the release
does not provide those learned assets. See [API examples](docs/API.md).

## Project structure

```text
alice/
  native/       Configuration, KDA/GQA Core, reference math, generation, tokenizer API
  bridge/       Separate gated cross-attention and semantic projections
  memory/       Scoped associative/fast banks, persistence and neural Reader
  runtime/      Local trusted-session identity
  cli.py        Architecture info, CPU smoke and caller-artifact generation
training/       Generic CLM engine, atomic checkpoints and optional NVML telemetry
examples/       Fresh artificial CPU demonstrations
tests/          Independent CPU tests
docs/           Architecture, memory, installation, development and API reference
licenses/       Applicable third-party license texts
```

## Memory system

`W_core`, `W_bridge`, `W_mem` and `W_fast` are independent components. The Reader
checks access grants before bank reads; fast writes require a trusted confirmed
event. Agent, public and user scopes are explicit. Persistence validates tensor
shapes, versions, Core identity and semantic ABI.

The shipped modules expose an experimental neural route into Core hidden
states. They **do not provide trained semantic recall** out of the box. A changed
Core or semantic encoder requires compatibility validation and potentially new
Bridge weights and re-encoded banks. Non-memory calls use the Core without a
Reader. The local authority is an application trust boundary, not a hardened
multi-tenant service. See [memory contracts](docs/MEMORY.md).

## Development

The training API takes token sequences owned and supplied by the caller. It
contains no acquisition adapters or bundled text collections. Documents stay
isolated in separate batch rows; cross-document packing is intentionally absent.
Checkpoints include optimizer, RNG and input-cursor state, with restricted loading.

```bash
python examples/checkpoint_resume.py
python examples/memory_tensors.py
```

These demonstrations use tiny fixtures and temporary files. See
[development](docs/DEVELOPMENT.md) and [API](docs/API.md) for contracts and limits.

## Testing

```bash
python -m pytest -q
python -m alice smoke
python -m build
```

The CPU suite checks architecture counts, causality and batch isolation,
gradients, generation boundaries, literal tokenizer controls, exact resume,
authorization, memory persistence and compatibility. Tests do not establish
large-model quality, CUDA numerical equivalence or natural-language recall.

## Roadmap

- Broaden independently reproducible numerical tests for optimized backends.
- Improve incremental generation while preserving reference equivalence.
- Extend documented memory-alignment interfaces and evaluation tooling.
- Keep source-only examples, compatibility contracts and reproducibility clear.

These are development directions, not claims of completed features or a promise
of a trained model release.

## License

Original Alice V2 code is released under the [MIT License](LICENSE).
Third-party code and dependencies retain their own terms; consult
[NOTICE.md](NOTICE.md), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and
[licenses/](licenses/).

## Contributing

Bug reports and focused pull requests are welcome. Read
[CONTRIBUTING.md](CONTRIBUTING.md) before submitting and
[SECURITY.md](SECURITY.md) before reporting a vulnerability.
