# Contributing

Alice V2 is an experimental source-code project. Bug fixes, clear documentation,
and small reproducible tests are welcome. For substantial changes, open an issue
first to discuss the behavior and scope.

Use Python 3.12 and a fresh virtual environment. Install a CPU build of PyTorch,
then the development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python -m pytest -q
python -m alice smoke
python examples/minimal_core.py
```

Keep changes focused. Describe the problem, the resulting behavior, and the
checks you ran. Test fixtures must be small artificial examples that run without
model downloads, trained weights, a GPU, or private services. State numerical
tolerances and supported execution modes when changing model operations.

Submit only code and documentation you are entitled to distribute. Contributions
are provided under this repository's MIT license unless an existing file has a
separate notice. Preserve third-party attribution and document the origin and
license of any newly adapted code in `NOTICE.md` and `THIRD_PARTY_LICENSES.md`.
Do not submit credentials, personal information, trained artifacts, or private
material in issues, pull requests, test fixtures, or logs.

For vulnerabilities, follow [SECURITY.md](SECURITY.md) before posting details.
