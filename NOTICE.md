# Notices

Alice V2 original code and documentation are Copyright (c) 2026 XRedMzK,
released under the [MIT License](LICENSE). Third-party notices below apply
to the indicated components and remain in force.

## Flash Linear Attention

`alice/native/reference.py` contains modified implementations derived from
Flash Linear Attention (FLA): `naive_attnres`, `naive_recurrent_kda`, and a
minimal parameter container based on `KimiDeltaAttention`. The KDA integration
in `alice/native/model.py` follows these interfaces.

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li.

FLA is licensed under MIT. Its complete license is reproduced in
[licenses/flash-linear-attention.MIT.txt](licenses/flash-linear-attention.MIT.txt).
The upstream [repository](https://github.com/fla-org/flash-linear-attention)
and [contributors](https://github.com/fla-org/flash-linear-attention/graphs/contributors)
provide the original implementation and attribution history.

Changes in this release include pure PyTorch tensor operations for the portable
CPU references, a reduced parameter container for the supported KDA configuration,
and separation of that reference implementation from the optional FLA CUDA
backend. These adaptations are not a replacement for the complete upstream FLA
library. KDA and Attention Residuals are upstream research methods integrated by
this project.

## Separately installed dependencies

PyTorch, NumPy, Hugging Face Tokenizers, and optional backend or telemetry
packages retain their respective licenses. Their source and binary distributions
are not bundled in this repository. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
for dependency scope and upstream license links.
