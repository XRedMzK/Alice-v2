# Architecture

[English overview](../README.md) · [Обзор по-русски](../README.ru.md) · [API](API.md)

## Default configuration

| Component | Configuration |
| --- | --- |
| Total Core parameters | 137,942,672 |
| Vocabulary / hidden width | 32,768 / 768 |
| Decoder layers | 16 |
| Mixer pattern | KDA, KDA, KDA, GQA, repeated four times |
| GQA query / KV heads | 12 / 4 |
| Head dimension | 64 |
| Feed-forward intermediate width | 2,048 |
| Feed-forward / normalization | SwiGLU / RMSNorm |
| Depth mixing | Block Attention Residuals, 8 branch sites per block (4 layers) |
| Positional encoding in GQA | RoPE |
| Maximum position window | 2,048 |
| Embedding and LM head | Tied |
| Optional Bridge insertion indices | 4 and 10, zero-based |

`NativeConfig.parameter_count()` counts the implementation without allocating
weights. The meta-device test checks the full instantiated parameter count.
Small configurations in examples are fixtures, not the default model.

## Core forward

`input_ids[B,T]` embeds into `hidden[B,T,D]`. Each layer mixes current and completed
depth sources with Block Attention Residuals, runs its causal token mixer, then
applies SwiGLU with another depth-mixing site. RMS normalization is used at the
branch sites and before the tied LM head. GQA normalizes projected queries and
keys, applies RoPE, and uses causal scaled dot-product attention.

KDA uses normalized queries and keys, short depthwise causal convolutions,
learned decay, a delta-rule recurrent state, and an output gate. Portable KDA
reference math accumulates its state in FP32. Its implementation and parameter
schema are derived from FLA under MIT; see [notices](../NOTICE.md).

The state, convolution history, attention and depth sources are local to one
forward and one batch row. There is no persistent inference KV/state cache in
this release. Supplying independent documents as separate rows preserves
isolation. Concatenating them into one row does not.

## Backends

- `reference`: portable Torch reference primitives, explicitly selected by CPU examples.
- `auto`: optional FLA when available and applicable, otherwise reference execution.
- `fla`: explicitly requests the optional optimized integration; missing dependency
  or unsupported execution is an error.

Inspect `model.execution_backends()` after a forward for actual dispatch.
Optimized execution is an optional integration, not a numerical-certification
claim. CPU tests establish reference behavior only.

## Experimental memory hook

`model.set_bridge_reader(callable)` installs an external callable receiving
`(layer_index, hidden[B,T,D])`. Its finite same-shaped delta is added once to
the current partial block sum, carried into completed depth history, and weighted
by subsequent AttnRes mixing. It does not register a separate depth source.
The callable is not registered inside Core parameters.
Removing it with `None` gives the ordinary path. A zero delta preserves the
ordinary path; the Core does not register zero-only sources.

The tensor interface does not itself train alignment or authorize bank reads.
The separate Reader and application provide those contracts; see [memory](MEMORY.md).

## Attribution

KDA, GQA, RoPE, RMSNorm, SwiGLU and Attention Residuals are existing technical
ideas integrated here. This repository claims original integration code only
where applicable; it does not claim invention of those algorithms. The actual
adapted source and its license are listed in [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md).
