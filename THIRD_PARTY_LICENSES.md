# Third-party licenses

The root [MIT License](LICENSE) covers Alice V2's original code and documentation.
The following attribution covers third-party source included or adapted in this
repository.

| Component | Included scope | License | Notice |
| --- | --- | --- | --- |
| [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) | Adapted PyTorch reference routines and reduced KDA parameter layout in `alice/native/reference.py`, used by the native core | MIT | Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li; full [license text](licenses/flash-linear-attention.MIT.txt) and changes in [NOTICE.md](NOTICE.md) |

The reference was checked against FLA revision
[`f2ca71c0afb3254b564471e152e73ba5d1cddcaa`](https://github.com/fla-org/flash-linear-attention/tree/f2ca71c0afb3254b564471e152e73ba5d1cddcaa).
The adapted files preserve upstream attribution. This repository does not bundle
FLA's CUDA kernels.

## Imported dependencies

These packages are installed separately. Listing a package here does not
relicense it under Alice V2's MIT license. The table identifies the primary
project licenses; installed distributions can include additional components and
notices, which remain part of those distributions.

| Package | Use | Primary upstream license |
| --- | --- | --- |
| [PyTorch](https://pytorch.org/) | Tensor operations, model modules, optimizer, checkpoint I/O | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/v2.11.0/LICENSE) |
| [NumPy](https://numpy.org/) | Random-state persistence for checkpoint/resume | [BSD-3-Clause](https://github.com/numpy/numpy/blob/v2.4.2/LICENSE.txt) |
| [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) | Byte-level BPE training and user-supplied tokenizer loading | [Apache-2.0](https://github.com/huggingface/tokenizers/blob/v0.22.1/LICENSE) |
| [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) | Optional CUDA KDA backend | [MIT](https://github.com/fla-org/flash-linear-attention/blob/main/LICENSE) |
| [NVIDIA nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/) | Optional NVML resource telemetry | BSD-3-Clause; NVIDIA copyright and license are retained in the installed `pynvml.py` |
| [pytest](https://pytest.org/) | Development and tests | [MIT](https://github.com/pytest-dev/pytest/blob/9.0.2/LICENSE) |
| [build](https://github.com/pypa/build) | Development and package builds | [MIT](https://github.com/pypa/build/blob/main/LICENSE) |

Optional CUDA packages install their own dependencies and license notices. NVIDIA
CUDA, drivers, and NVML are separate software, subject to their own terms, and
are not distributed here.
