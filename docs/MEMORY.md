# Experimental neural memory

[Architecture](ARCHITECTURE.md) · [API](API.md) · [Development](DEVELOPMENT.md)

The source provides a gated cross-attention Bridge and separate tensor banks.
It does not include trained Bridge weights, populated banks, or a demonstration
of learned language Recall. Unit tests check tensor flow, access boundaries,
persistence and compatibility. These checks do not establish that an untrained
Core can turn a retrieved value into a correct textual answer.

## Components

| Component | Role | Update boundary |
| --- | --- | --- |
| `W_core` | Native token model and hidden states | Independent model training |
| `W_bridge` | Gated cross-attention producing hidden-state deltas | Explicit Bridge optimization |
| `W_mem` | Trainable associative key/value parameter bank | Explicit consolidation |
| `W_fast` | Fixed-capacity event-updated tensor bank | Trusted, confirmed event |

`BridgeConfig` selects dimensions, attention heads and insertion sites. The
standard Core exposes hooks after zero-based layer indices 4 and 10. Attaching
an external reader does not register its parameters as Core parameters.

`FrozenSemantic` contains fixed linear key/value projections. These random
projections define coordinates; they are not a pretrained semantic model.
Changing their weights changes the memory ABI.

`AssociativeBank` reads values with cosine-softmax attention over active slots.
`FastMemory` performs the same neural read using event-updated buffers. String
key IDs locate slots for confirmed writes; they are not used to look up values
during neural reading. Empty banks return zero. `W_fast` rejects new entries
when full rather than silently evicting earlier associations, bounds each update
and treats a repeated identical event as idempotent.

## Trusted access

`LocalSession.create()` binds the local session to the current POSIX OS UID.
`MemoryAuthority` issues signed sessions, read/write/publish grants and confirmed
events. It separates `agent`, `public` and `user/<principal>` namespaces. Shared
writes require the explicitly requested host-operator capability. One user's
grant cannot authorize another user's namespace.

An external service must authenticate its users before calling
`issue_verified_session`. This method is a trusted host adapter, not remote
login or a model-callable authentication tool. The host also decides whether an
event is confirmed. Signing an event does not independently verify the truth of
its content. Arbitrary Python code running as the same OS user is inside this
trust boundary.

Use `NeuralMemoryReader` and `MemoryStore` for access-controlled operations.
They validate grants before touching bank tensors or disk artifacts. The raw
`AssociativeBank`/`FastMemory` forward methods are low-level tensor primitives
for already-authorized trusted code; they are not standalone security services.
Keep the authority and operator methods outside model-controlled tools.

## Reading through Core hooks

A reader receives explicitly authorized `BankBinding` objects. Call
`reader.begin(prefix_lengths)` once per request before invoking Core, then attach
it with `core.set_bridge_reader(reader)`. Remove it with
`core.set_bridge_reader(None)` when memory is not requested. That bypass avoids
an injection into ordinary generation.

At the first hook, the reader encodes the final position of the trusted request
prefix, before Bridge insertion. It pins that query throughout full-prefix
autoregressive decoding. It masks deltas before that prefix position. All bank
and Bridge tensor versions are pinned for the request; a write during the request
requires starting a new reader request. The reader accepts `mem`, `fast` and
`joint` modes. Joint reading favors a matching fast entry over an older matching
associative entry.

Cosine thresholds are geometric gates, not calibrated correctness guarantees.
A rejected or absent match gives zero neural content. This module does not
implement a typed user-facing refusal, a text router, automatic fact extraction,
or arbitrary conversational memory. The application must explicitly decide
whether to answer, refuse or bypass memory. Values must not be inserted as text
into a prompt and presented as evidence of neural reading.

Run the independent tensor demonstration:

```bash
python examples/memory_tensors.py
```

## Persistence and compatibility

`MemoryABI` pins Core architecture and weights, tokenizer, semantic projections,
shape and hook schema. Supply hashes computed from your own compatible artifacts;
matching tensor dimensions alone is insufficient. After changing Core or the
semantic projections, use a new ABI and independently validate the Bridge and
bank encoding. Do not relabel incompatible weights to make them load.

`MemoryStore(root, authority)` creates a private local directory and controller
key. It writes immutable component versions, checks owner and signed metadata,
checks tensor checksums and shapes, and uses restricted tensor loading. Runtime
bank files and controller secrets are private application outputs, not source
release assets. Protect this directory with the same care as other local state.
The store is intended for a trusted local host; it is not an adversarial
multi-process filesystem sandbox.

Loading an explicit version pins it. Publishing an active version additionally
requires a matching accepted evaluation receipt from the trusted controller.
The receipt mechanism binds a decision to specific tensors; it does not run an
evaluator or manufacture evidence. Restart with the same protected store allows
new local authority sessions to load compatible immutable versions.

## Experimental optimization contract

Core, Bridge and memory have separate ownership and parameter sets. When training
a Bridge candidate, freeze Core and `W_mem`. During ordinary `W_mem`
consolidation, freeze Core and Bridge. `W_fast` has no optimizer and only changes
through confirmed bounded events. The generic Trainer does not assemble or
freeze a multi-component memory-training objective for you; select parameters
and freeze the other modules explicitly before constructing an optimizer.

A useful alignment experiment needs independent keys and values, an absent-memory
control, shuffled-value controls, owner isolation, restart and updates. A probe
that can classify memory tensors is insufficient: verify the effect on actual
autoregressive output separately. The source release makes no learned-Recall or
production-readiness claim.
