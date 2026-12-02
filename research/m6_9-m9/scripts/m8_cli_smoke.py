"""Replay the public B lifecycle through separate invocations of the local user's CLI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.m8_baseline import ROOT, read, sha


def smoke(output):
    output.mkdir(parents=True, exist_ok=False)
    store = output / "store"
    rows = []
    overrides = {"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1"}
    devices = subprocess.check_output(["nvidia-smi", "--list-gpus"], text=True).splitlines()
    if len(devices) != 1 or "RTX 5090" not in devices[0]:
        raise ValueError("This public qualification expects one RTX 5090")

    def invoke(*args):
        cmd = [sys.executable, "-m", "scripts.m8_memory", "--store", str(store), "--seed", "7201", *args]
        logfile = output / f"{len(rows) + 1:02}-{args[0]}.stderr.log"
        with logfile.open("x", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8",
                                    cwd=ROOT, env={**os.environ, **overrides})
            stdout, _ = proc.communicate()
        rows.append({"argv": cmd, "pid": proc.pid, "returncode": proc.returncode, "stdout": stdout,
                     "stderr_path": logfile.name, "stderr_sha256": sha(logfile)})
        (output / "steps.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
        print(f"{len(rows)} {args[0]} {proc.returncode}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"CLI command failed. See {logfile}.")
        return stdout.rstrip("\n") if args[0] == "ask" else json.loads(stdout)

    first_event = ("event-public-pie", "Ты любишь пироги")
    current = "Что ты любишь сейчас?"
    acquire = invoke("acquire", *first_event)
    fast = invoke("ask", current, "--source", "fast")
    first = invoke("consolidate")
    cold = invoke("ask", current, "--source", "mem")
    replay = invoke("acquire", *first_event)
    update = invoke("acquire", "event-public-ice-cream", "Теперь ты любишь мороженое")
    mixed = invoke("ask", "Как менялись твои любимые десерты от первого до нынешнего?", "--source", "combined")
    second = invoke("consolidate")
    now = invoke("ask", current, "--source", "mem")
    past = invoke("ask", "Что ты любила перед этим?", "--source", "mem")
    rollback = invoke("rollback", first["version"])
    after = invoke("ask", current, "--source", "mem")
    heads = list(store.glob("*/lifecycle.json"))
    if len(heads) != 1:
        raise RuntimeError("The local CLI should produce one personal partition")
    head = read(heads[0])
    versions = []
    for ref in (first, second):
        folder = heads[0].parent / "W_mem" / ref["version"]
        manifest = read(folder / "manifest.json")
        if (manifest["owner_uid"] != os.getuid() or manifest["scope"] != head["scope"] or
                not manifest["validated"] or ref["weights_sha256"] != sha(folder / "weights.safetensors")):
            raise ValueError("CLI checkpoint integrity or local owner differs")
        versions.append({"version": ref["version"], "manifest_sha256": sha(folder / "manifest.json"),
                         "weights_sha256": ref["weights_sha256"], "evaluation_sha256": sha(folder / "evaluation.json")})
    checks = {
        "fresh_processes": len({row["pid"] for row in rows}) == len(rows) == 12,
        "independent_fast": acquire["version"] is None and acquire["pending"] == 1 and fast == "пироги",
        "first_commit": first["passed"] and first["pending"] == 0 and cold == fast,
        "deduplication": replay["version"] == first["version"] and replay["idempotent"] and
                         replay["pending"] == 0 and replay["seen"] == 1,
        "mixed_timeline": update["pending"] == 1 and update["version"] == first["version"]
                          and mixed == "пироги\nмороженое",
        "second_commit": second["passed"] and second["pending"] == 0 and second["version"] != first["version"],
        "current_and_previous": now == "мороженое" and past == "пироги",
        "rollback": rollback["version"] == head["version"] == first["version"] and after == cold,
        "fast_cleanup": not head["pending"] and not list(store.glob("*/W_fast/*.safetensors")),
    }
    result = {"checks": checks, "passed": all(checks.values()), "environment": overrides,
              "cwd": str(ROOT), "devices": devices, "uid": os.getuid(), "scope": head["scope"], "seed": 7201,
              "steps_sha256": sha(output / "steps.json"), "versions": versions, "abi": head["abi"],
              "script_sha256": sha(Path(__file__)), "cli_sha256": sha(ROOT / "scripts/m8_memory.py")}
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(checks))
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/m8/cli-smoke")
    args = parser.parse_args()
    raise SystemExit(int(not smoke(args.output.resolve())))
