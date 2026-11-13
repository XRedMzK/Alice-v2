# API

## Native Core

```python
from alice.native import NativeConfig, AliceNativeCore

config = NativeConfig()  # metadata only; does not allocate a model
assert config.parameter_count() == 137_942_672
```

`NativeConfig.from_dict(mapping)` rejects unknown fields. `to_dict()` produces
JSON-compatible metadata. `architecture_manifest()` and `architecture_hash()`
identify architecture configuration, not learned semantic compatibility.

`AliceNativeCore(config)` allocates randomly initialized parameters. Its forward
accepts integer IDs `[B,T]` and returns logits `[B,T,V]`.
`logits_to_keep=1` projects only the final position. IDs, shapes and context
limits are validated. No causal cache is retained between forwards.
`parameter_counts()`, `tensor_manifest()` and `execution_backends()` expose
implementation metadata.

## Generation

```python
import torch
from alice.cli import tiny_config
from alice.native import AliceNativeCore
from alice.native.generation import generate

model = AliceNativeCore(tiny_config()).eval()
result = generate(
    model, torch.tensor([[1, 11, 12]], dtype=torch.long),
    max_new_tokens=3, valid_token_ids=list(range(64)),
    eos_token_ids=(2,), stop_token_ids=(6,), temperature=0.0,
)
print(result.token_ids, result.stop_reason)
```

This is a random fixture. Generation handles one prefix at a time and recomputes
the full prefix per token. `GenerationResult` contains newly emitted IDs
(including a terminal token), stop reason and elapsed seconds. Optional
`cancelled`, `time_limit_s`, `temperature`, `top_p`, `top_k` and `seed` control
bounded decoding. Time and cancellation are checked at completed-forward
boundaries; they cannot interrupt an in-flight kernel or compilation.

## Tokenizer interface

`alice.native.tokenizer.NativeTokenizer(path)` accepts a locally supplied
byte-level BPE asset and validated sidecar. Vocabulary capacity is independent
of actual trained merge count. Reserved IDs are PAD=0, BOS=1, EOS=2, UNK=3,
THINK=4, ANSWER=5 and STOP=6.

`encode_user_text(text)` preserves literal untrusted text without introducing
reserved control IDs. `encode(text, add_bos=False, add_eos=False)` is the trusted
protocol-oriented encoder. `decode(ids, skip_special_tokens=False)` checks ID
bounds. No learned tokenizer asset is bundled.

`train_native_tokenizer(files, output_path, vocab_size=32768, min_frequency=2)`
learns only from caller-selected local UTF-8 files. It emits a local tokenizer
and sidecar, without source inventories. Callers own all split, privacy,
permission and contamination decisions. This function is not used by installation.

CLI generation with your own compatible artifacts:

```bash
alice generate --config model-config.json --tokenizer tokenizer.json \
  --weights model-state.pt --prompt 'Hello' --max-new-tokens 32
```

The weights input must be a pure tensor `state_dict`, rather than a full optimizer
checkpoint. These paths are generic placeholders. The CLI never searches for
artifacts in another checkout or calls a remote model service.

## Training and Resume

```python
from training import DocumentBatchStream, Trainer, TrainingConfig
```

`TrainingConfig(total_steps=..., learning_rate=..., warmup_steps=...,
gradient_accumulation=..., bf16=..., clip_norm=..., weight_decay=...)`
sets a finite optimizer schedule.

`DocumentBatchStream(documents, sequence_length, batch_size, pad_id=0)` provides
one deterministic document-local pass over caller token sequences.

`Trainer(model, config, stream, device="cpu", monitor=None)` exposes `step()`,
`fit(steps=None)`, `save(path)` and `resume(path)`. Streams and RNG state are
restored with the optimizer. See the executable
[checkpoint example](../examples/checkpoint_resume.py) and [development contracts](DEVELOPMENT.md).

The generic `training.checkpoint` helpers use atomic replacement and
`weights_only=True` deserialization. Use only trusted artifacts; restricted
loading is not a guarantee against corruption or excessive memory allocation.

## Experimental memory

`alice.bridge.neural` provides `BridgeConfig`, `GatedMemoryBridge`, and frozen
semantic projections. `alice.memory.neural` provides `MemoryABI`,
`MemoryAuthority`, `AssociativeBank`, `FastMemory` and `MemoryStore`.
`alice.memory.reader.NeuralMemoryReader` binds authorized banks to Core hooks.

See [memory contracts](MEMORY.md) and the executable
[tensor example](../examples/memory_tensors.py). Authority calls belong to trusted
application code. A text prompt cannot grant itself access or confirm an event.
