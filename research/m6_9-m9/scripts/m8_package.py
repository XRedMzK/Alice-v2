"""Build, verify or reproduce the engineering evidence for an M8 lifecycle release."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
M8 = ROOT / "experiments/m8"
BASE = ROOT / "experiments/m7_4"
WORK = BASE / "workspace"
OLD = WORK / "experiments/m7_2"
RELEASE = M8 / "release"
REPORT = ROOT / "docs/M8_MEMORY_LIFECYCLE_REPORT.md"
SEEDS = ("7201", "7202", "7203")
ARCHIVES = ("sources.tar.gz", "evidence.tar.gz")
TEST_SUBJECTS = ("alice/memory/m8_store.py", "alice/memory/m8_neural.py",
                 "training/m8_runtime.py", "scripts/m8_audit.py")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pretty(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def safe(name):
    p = Path(name)
    return (bool(p.parts) and not p.is_absolute() and all(
        not part.startswith(".") and part != "__pycache__" and not part.endswith((".key", ".pem"))
        and part not in ("sealed_nonce", "credentials", "credentials.json", "secrets.json")
        for part in p.parts) and "\n" not in name)


def relative(path):
    name = str(path.relative_to(ROOT))
    check(safe(name) and path.resolve() == ROOT / name and path.is_file(),
          f"Unexpected file, symlink or unsafe name {name}")
    return name


def cpu_env():
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def engineering():
    directory = M8 / "engineering"
    directory.mkdir(parents=True, exist_ok=True)
    cases = sorted(ROOT.glob("tests/test_m8*.py"))
    check(all((ROOT / "tests" / f"test_m8_{part}.py") in cases for part in ("neural", "store")),
          "M8 engineering tests are missing")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        folder = Path(temp)
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   "--junitxml", str(folder / "tests.xml"), *map(relative, cases)]
        with (folder / "tests.log").open("wb") as log:
            result = subprocess.run(command, env=cpu_env(), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        suites = ElementTree.parse(folder / "tests.xml").getroot().findall("testsuite")
        counts = {k: sum(int(s.attrib[k]) for s in suites)
                  for k in ("tests", "failures", "errors", "skipped")}
        receipt = dict(exit_code=result.returncode, junit=counts,
                       passed=result.returncode == 0 and counts["tests"] >= 14 and
                       counts["failures"] == counts["errors"] == counts["skipped"] == 0,
                       python=platform.python_version(), cuda_visible_devices="",
                       tests_sha256={relative(p): sha(p) for p in cases},
                       code_sha256={name: sha(ROOT / name) for name in TEST_SUBJECTS},
                       files_sha256={p.name: sha(p) for p in folder.iterdir()})
        (folder / "summary.json").write_bytes(pretty(receipt))
        for file in folder.iterdir():
            file.replace(directory / file.name)
    check(receipt["passed"], "Engineering regression failed; inspect engineering/tests.log")
    return receipt


def source_paths(reg):
    # Traverse static imports of the actual runtime, scorer, CLI, tools and tests,
    # including imports inside functions and modules from qualified source copies.
    starts = set(ROOT / p for p in reg["sources"])
    for pattern in ("scripts/m8*.py", "alice/memory/m8*.py", "training/m8*.py",
                    "tests/test_m8*.py", "configs/m8/*.json", "requirements*.lock",
                    "configs/m7_0/protocol.json", "configs/m7_1/protocol.json"):
        starts.update(ROOT.glob(pattern))
    starts.update((ROOT / "pyproject.toml", ROOT / "alice-v2-refactored.json",
                   ROOT / "training/m70_data.py", ROOT / "training/m71_data.py",
                   ROOT / "docs/ARCHITECTURE_AUDIT.md",
                   BASE / "package_evidence.py", BASE / "strict_readback.py",
                   BASE / "run_registered_checks.sh", BASE / "candidate-sources.json",
                   BASE / "SHA256SUMS", WORK / "external/qwen3-4b-reader/receipt.json",
                   OLD / "protocol/preregistration.json", OLD / "final/candidate.json",
                   OLD / "final/candidate-files.json", ROOT / "docs/M7_4_ARCHITECTURE_PROMOTION_REPORT.md"))
    queue = list(starts)
    seen = set()
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        if path.suffix != ".py":
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        package = path.relative_to(ROOT).parts[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = list(package[:len(package) - node.level + 1]) if node.level else []
                if node.module:
                    base += node.module.split(".")
                modules = [".".join(base), *[".".join([*base, a.name]) for a in node.names]]
            else:
                continue
            for mod in modules:
                if not mod or mod.split(".")[0] not in ("alice", "scripts", "training", "experiments"):
                    continue
                pieces = mod.split(".")
                for i in range(1, len(pieces) + 1):
                    p = ROOT.joinpath(*pieces[:i]) / "__init__.py"
                    if p.is_file() and p not in seen:
                        queue.append(p)
                p = ROOT.joinpath(*pieces).with_suffix(".py")
                if p.is_file() and p not in seen:
                    queue.append(p)
    return seen


def evidence_paths():
    result = {REPORT}
    suffixes = {".json", ".jsonl", ".log", ".xml", ".safetensors", ".txt", ".md", ".tsv"}
    for top in M8.iterdir():
        if top.name == "release" or top.name.startswith("."):
            continue
        for p in top.rglob("*") if top.is_dir() else [top]:
            if p.is_file() and safe(str(p.relative_to(ROOT))):
                check(p.suffix in suffixes, f"Unexpected evidence type: {p}")
                result.add(p)
    bound = read(OLD / "final/candidate-files.json")["bridges"]
    for seed in SEEDS:
        for name, digest in bound[seed].items():
            path = OLD / "candidates" / f"seed-{seed}" / name
            check(sha(path) == digest, f"M7.4 Bridge changed {path}")
            result.add(path)
    return result


def local_audit(run):
    supplementary = read(M8 / "owner_audit_registration.json")
    check(supplementary["schema"] == "alice.m8.supplementary-isolation.v1" and
          supplementary["registration_sha256"] == sha(run / "registration.json") and
          supplementary["sources"] == {"scripts/m8_owner_audit.py": sha(ROOT / "scripts/m8_owner_audit.py")},
          "Owner-isolation checker differs from its supplementary registration")
    audits = (("scripts.m8_audit", "audit.json"), ("scripts.m8_owner_audit", "owner-audit.json"))
    with tempfile.TemporaryDirectory() as temp:
        for module, name in audits:
            dest = Path(temp) / name
            subprocess.run([sys.executable, "-m", module, "--run", str(run), "--output", str(dest)],
                           check=True, cwd=ROOT, env=cpu_env(), stdout=subprocess.DEVNULL)
            reconstructed = read(dest)
            check(reconstructed == read(run / name), f"Independent local reconstruction differs: {name}")
            check(reconstructed["passed"] and set(reconstructed["seeds"]) == set(SEEDS)
                  and all(reconstructed["seeds"][s]["passed"] for s in SEEDS),
                  f"Three-seed PASS is required: {name}")


def environment():
    import torch
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).splitlines()
    packages = {p.metadata["Name"]: p.version for p in metadata.distributions()}
    return dict(python=platform.python_version(), machine=platform.machine(), kernel=platform.release(),
                cuda_build=torch.version.cuda, visible_devices_during_qualification="0",
                nvidia_smi=hardware, packages=dict(sorted(packages.items())))


def make_archive(target, paths):
    digests = {}
    with target.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mtime=0,
                                                 mode="wb", compresslevel=2) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for p in sorted(paths):
                name = relative(p)
                data = p.read_bytes()
                digests[name] = hashlib.sha256(data).hexdigest()
                header = tarfile.TarInfo(name)
                header.mode, header.size = 0o644, len(data)
                tar.addfile(header, io.BytesIO(data))
    return digests


def check_archive(path, entries, local):
    members = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            name = member.name
            check(member.isfile() and safe(name) and name not in members and name in entries,
                  f"Unsafe or unexpected archive entry: {name}")
            with tar.extractfile(member) as f:
                members[name] = hashlib.file_digest(f, "sha256").hexdigest()
            if local:
                p = ROOT / name
                check(relative(p) == name and sha(p) == members[name], f"Local file differs: {name}")
    check(members == entries, f"Archive inventory or digest differs in {path.name}")


def checksum_text(folder):
    return "".join(f"{sha(folder / name)}  {name}\n" for name in
                   sorted(["manifest.json", "environment.json", *ARCHIVES]))


def verify(folder, local=False):
    info = read(folder / "manifest.json")
    check(info["schema"] == "alice.memory-lifecycle.release.v1" and info["passed"], "Invalid manifest")
    check((folder / "SHA256SUMS").read_text() == checksum_text(folder), "Release checksums differ")
    check(info["environment_sha256"] == sha(folder / "environment.json"), "Environment hash differs")
    for name in ARCHIVES:
        bundled = info["archives"][name]
        check(sha(folder / name) == bundled["sha256"], "Archive hash differs")
        check_archive(folder / name, bundled["members_sha256"], local)
    if local:
        run = ROOT / info["qualification"]
        local_audit(run)
        subprocess.run([sys.executable, "-m", "scripts.m8_baseline", "verify"], check=True,
                       cwd=ROOT, env=cpu_env(), stdout=subprocess.DEVNULL)
    return {"passed": True, "manifest_sha256": sha(folder / "manifest.json"),
            "checksums_sha256": sha(folder / "SHA256SUMS"),
            "archives": {k: len(v["members_sha256"]) for k, v in info["archives"].items()}}


def collect(run):
    run = run.resolve()
    check(run.is_relative_to(M8) and run != M8, "Qualification must be in the M8 experiment")
    registration = read(run / "registration.json")
    for name, digest in registration["sources"].items():
        check(relative(ROOT / name) == name and sha(ROOT / name) == digest, f"Changed registered file {name}")
    suite = read(M8 / "engineering/summary.json")
    check(suite["passed"] and suite["tests_sha256"] == {relative(p): sha(p)
          for p in ROOT.glob("tests/test_m8*.py")}, "Stale or missing engineering evidence")
    check(suite["code_sha256"] == {name: sha(ROOT / name) for name in TEST_SUBJECTS},
          "Engineering subjects changed since regression")
    for name, value in suite["files_sha256"].items():
        check(sha(M8 / "engineering" / name) == value, "Engineering logs changed")
    local_audit(run)
    prereq = read(BASE / "evidence-sha256.json")
    check(prereq["result"] and sha(BASE / "evidence-sha256.json") == registration["baseline"]["evidence_sha256"],
          "Unrecognized M7.4 reference")
    if RELEASE.exists():
        # Publication is immutable. Continue to verify an already completed run.
        check(read(RELEASE / "manifest.json")["qualification"] == str(run.relative_to(ROOT)),
              "Another qualification already occupies this release")
        return verify(RELEASE, local=True)
    with tempfile.TemporaryDirectory(dir=M8, prefix=".pack-") as temp:
        output = Path(temp) / "release"
        output.mkdir()
        (output / "environment.json").write_bytes(pretty(environment()))
        records = {}
        for name, paths in zip(ARCHIVES, (source_paths(registration), evidence_paths()), strict=True):
            entries = make_archive(output / name, paths)
            records[name] = {"sha256": sha(output / name), "members_sha256": entries}
        info = dict(schema="alice.memory-lifecycle.release.v1", passed=True, seeds=list(SEEDS),
                    qualification=str(run.relative_to(ROOT)), registration_sha256=sha(run / "registration.json"),
                    independent_audit_sha256=sha(run / "audit.json"),
                    owner_audit_sha256=sha(run / "owner-audit.json"),
                    report_sha256=sha(REPORT), archives=records,
                    environment_sha256=sha(output / "environment.json"),
                    frozen_m74_evidence_sha256=sha(BASE / "evidence-sha256.json"),
                    external_models=prereq["external_models"],
                    qualification_entrypoint="scripts/m8_qualify.py",
                    reproduce=[".venv/bin/python", "-m", "scripts.m8_qualify", "reproduce", "--registration",
                               str((run / "registration.json").relative_to(ROOT)), "--run", "<fresh-directory>"],
                    local_audit="Independent HMAC reconstruction uses original local owner keys. "
                                "Distributable artifacts contain signed records and checksums. "
                                "The preserved M7.4 baseline and both hash-pinned external model snapshots "
                                "are prerequisites for a full repeat including prior regressions.")
        (output / "manifest.json").write_bytes(pretty(info))
        (output / "SHA256SUMS").write_text(checksum_text(output))
        result = verify(output)
        output.rename(RELEASE)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("engineering", "collect", "verify"))
    parser.add_argument("--run", type=Path, default=M8 / "qualification-v1")
    parser.add_argument("--release", type=Path, default=RELEASE, help="release directory to verify")
    parser.add_argument("--local", action="store_true", help="verify original files and signed local stores")
    args = parser.parse_args()
    if args.action == "engineering":
        result = engineering()
    elif args.action == "collect":
        result = collect(args.run)
    else:
        result = verify(args.release.resolve(), args.local)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
