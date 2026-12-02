"""Verify the frozen M7.4 release and replay its CPU regressions outside the release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/m8/m74_baseline.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def run(directory, *arguments):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=str(directory))
    return subprocess.check_output([sys.executable, *map(str, arguments)], cwd=directory, env=env)


def verify(package, lock, reader_dir):
    evidence_path = package / "evidence-sha256.json"
    check(sha(evidence_path) == lock["evidence_sha256"] and
          sha(package / "SHA256SUMS") == lock["checksums_sha256"], "M7.4 evidence root differs")
    evidence = read(evidence_path)
    verifier = package / "package_evidence.py"
    check(sha(verifier) == evidence["local_files_sha256"][str(verifier.relative_to(ROOT))],
          "M7.4 verifier differs")
    reader = ["--reader-model-dir", reader_dir] if reader_dir else []
    summary = json.loads(run(package, verifier, "verify", *reader))
    final = package / "workspace/experiments/m7_2/final"
    check(summary["promotion"] and evidence["candidate_sha256"] == lock["candidate_sha256"] and
          read(final / "candidate.json")["bridges_sha256"] == lock["bridge_bundles_sha256"],
          "The release does not identify the three promoted Bridge bundles")
    return summary


def regress(package, lock, reader_dir, output):
    check(not output.is_relative_to(package), "Regression outputs must be outside the M7.4 release")
    workspace = package / "workspace"
    final = workspace / "experiments/m7_2/final"
    receipt = verify(package, lock, reader_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".regression-", dir=output) as tmp:
        work = Path(tmp)
        # The historical auditor rechecks all HMAC signatures on the trusted host.
        reader = ["--reader-checkpoint", reader_dir] if reader_dir else []
        run(workspace, "-m", "scripts.m72_audit", "--output", work / "posthoc_audit.json", *reader)
        run(workspace, package / "strict_readback.py", "--output", work / "strict_readback.json")
        run(workspace, "-m", "scripts.m72_eval", "tests", "--root", work / "engineering")
        audit = read(work / "posthoc_audit.json")
        original = read(final / "posthoc_audit.json")
        # A verified mirror can move from the original mounted volume.
        for report in (audit, original):
            report["verified_4b_question_encoder"].pop("verified_location")
        check(audit == original and audit["checks_verified"] and audit["reconstructed_promotion"],
              "Independent reconstruction differs from M7.4")
        check(read(work / "strict_readback.json") == read(final / "strict_readback.json"),
              "Strict token/EOS recount differs")
        suite = read(work / "engineering/tests.json")
        old_suite = read(final / "engineering/tests.json")
        for key in ("selectors", "tests_sha256", "code_digest", "junit", "passed", "exit_code"):
            check(suite[key] == old_suite[key], f"M7.4 engineering regression differs at {key}")
        files = sorted(p.relative_to(work) for p in work.rglob("*") if p.is_file())
        receipt.update(registered_seed_checks={
            seed: result["gates_passed"] for seed, result in audit["seeds"].items()},
            acl_denials=sum(result["acl_denials"] for result in audit["seeds"].values()),
            raw_rows_recounted=sum(result["raw_rows"] for result in audit["seeds"].values()),
            junit=suite["junit"], baseline_sha256=sha(LOCK),
            files_sha256={str(path): sha(work / path) for path in files})
        (work / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        for path in [*files, Path("summary.json")]:
            (output / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).replace(output / path)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "regress"))
    parser.add_argument("--reader-model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/m8/baseline")
    args = parser.parse_args()
    lock = read(LOCK)
    package = (ROOT / lock["package"]).resolve()
    reader_dir = args.reader_model_dir.resolve() if args.reader_model_dir else None
    result = (verify(package, lock, reader_dir) if args.phase == "verify" else
              regress(package, lock, reader_dir, args.output.resolve()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
