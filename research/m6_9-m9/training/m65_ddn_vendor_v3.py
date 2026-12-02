"""Pinned DDN operator imports in a private namespace, without replacing FLA.

Only absolute imports of ``fla.ops.ddn`` are rewritten. Common Alice FLA
modules (including Block AttnRes, KDA, convolutions and gate kernels) continue
to resolve to the existing installation. Downloaded source remains immutable.
The upstream DDN and bundled FLA licenses are MIT; exact notices remain in
the SHA-verified source archive and are reported by source_manifest().
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.util
import importlib.metadata
import json
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "d62f906ba88b9a482425b85aaabd9acc83da26c8"
PRIVATE = "alice_m65_ddn_upstream_v3"
SOURCE = ROOT / "data/m6_5/ddn-plan-v3/upstream" / ("DualDeltaNet-" + COMMIT)
RECEIPT = ROOT / "docs/evidence/m6_5/ddn_plan_v3/ddn_upstream_archive_v1.json"
_FINDER = None


class DDNDependencyError(RuntimeError):
    """An unavailable pinned dependency is a failed gate, never a fallback."""


def source_manifest():
    record = json.loads(RECEIPT.read_text())
    if not record.get("passed") or record.get("commit") != COMMIT:
        raise RuntimeError("DDN source receipt does not pin the accepted revision")
    files = {}
    for row in record["files"]:
        relative = Path(row["path"])
        path = ROOT / relative
        if not path.is_relative_to(SOURCE):
            raise RuntimeError("DDN receipt contains an unrelated source path")
        source_relative = path.relative_to(SOURCE)
        if str(source_relative).startswith("fla/ops/ddn/") or str(source_relative) in ("LICENSE", "fla/LICENSE"):
            if path.is_symlink() or not path.is_file() or path.stat().st_size != row["bytes"]:
                raise RuntimeError("DDN source identity changed: " + str(relative))
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise RuntimeError("DDN source SHA changed: " + str(relative))
            files[str(source_relative)] = row["sha256"]
    if "fla/ops/ddn/core.py" not in files:
        raise RuntimeError("Pinned DDN core source missing")
    return {"version": "alice.m65.ddn-private-source.v3", "commit": COMMIT,
            "repository": "https://github.com/ReichtumQian/DualDeltaNet",
            "archive_sha256": record["archive_sha256"], "namespace": PRIVATE,
            "transformation": "literal fla.ops.ddn -> private namespace in import source only",
            "files": files, "common_FLA_replaced": False,
            "pinned_optional_training_dependency": "tilelang==0.1.12"}


class _SourceLoader(importlib.abc.Loader):
    def __init__(self, name, path, package):
        self.name, self.path, self.package = name, path, package

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(self.path)
        if self.package:
            module.__path__ = [str(self.path.parent)]
        raw = self.path.read_bytes()
        transformed = raw.replace(b"fla.ops.ddn", PRIVATE.encode())
        exec(compile(transformed, str(self.path), "exec", dont_inherit=True), module.__dict__)


class _SourceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != PRIVATE and not fullname.startswith(PRIVATE + "."):
            return None
        suffix = fullname[len(PRIVATE):].lstrip(".")
        base = SOURCE / "fla/ops/ddn"
        if suffix:
            base = base.joinpath(*suffix.split("."))
        package = base / "__init__.py"
        file = base.with_suffix(".py")
        chosen, is_package = (package, True) if package.is_file() else (file, False)
        if not chosen.is_file():
            return None
        return importlib.util.spec_from_loader(fullname, _SourceLoader(fullname, chosen, is_package),
                                               origin=str(chosen), is_package=is_package)


def _register():
    global _FINDER
    source_manifest()
    if _FINDER is None:
        _FINDER = _SourceFinder()
        sys.meta_path.insert(0, _FINDER)


def dependency_status():
    """Read-only presence checks; does not initialize CUDA or install packages."""
    status = {}
    for name in ("torch", "triton", "tilelang"):
        spec = importlib.util.find_spec(name)
        status[name] = None if spec is None else spec.origin
    try:
        status["tilelang_version"] = importlib.metadata.version("tilelang")
    except importlib.metadata.PackageNotFoundError:
        status["tilelang_version"] = None
    return status


@lru_cache(maxsize=1)
def load_ddn_ops():
    """Return the pinned chunk/train and fused-recurrent/inference operators."""
    status = dependency_status()
    if status["tilelang"] is None:
        raise DDNDependencyError("Pinned DDN training requires tilelang==0.1.12; it is unavailable. No fallback is enabled.")
    if status["tilelang_version"] != "0.1.12":
        raise DDNDependencyError("DDN requires exactly tilelang==0.1.12; found " + str(status["tilelang_version"]))
    _register()
    chunk = importlib.import_module(PRIVATE + ".chunk").chunk_ddn
    recurrent = importlib.import_module(PRIVATE + ".fused_recurrent").fused_recurrent_ddn
    return chunk, recurrent


def load_author_reference():
    """Load only the author's CPU oracle, without importing TileLang/GPU ops.

    Parent namespaces have no executable __init__: the author's public root
    eagerly imports chunk kernels even for naive.py. This separate reference
    namespace avoids that packaging dependency without editing its equations.
    """
    import types
    reference_name = PRIVATE + "_reference"
    if reference_name + ".naive" in sys.modules:
        return sys.modules[reference_name + ".naive"].naive_recurrent_ddn
    manifest = source_manifest()
    prefix = SOURCE / "fla/ops/ddn"
    for suffix in ("", ".backends", ".backends.reference"):
        name = reference_name + suffix
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(prefix.joinpath(*suffix.lstrip(".").split(".")))]
            module.__package__ = name
            sys.modules[name] = module
    for suffix, relative in ((".backends.reference.recurrent_fwd", "backends/reference/recurrent_fwd.py"),
                             (".naive", "naive.py")):
        name = reference_name + suffix
        module = types.ModuleType(name)
        path = prefix / relative
        module.__file__, module.__package__ = str(path), name.rpartition(".")[0]
        sys.modules[name] = module
        raw = path.read_bytes().replace(b"fla.ops.ddn", reference_name.encode())
        exec(compile(raw, str(path), "exec", dont_inherit=True), module.__dict__)
    return sys.modules[reference_name + ".naive"].naive_recurrent_ddn
