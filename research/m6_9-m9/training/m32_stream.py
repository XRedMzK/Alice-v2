"""Fresh, deterministic M3.2 examples with orbit-disjoint holdout partitions.

Each canonical reverse/complement orbit is visited at most once in a stage.
An independent hash chooses which orbit member becomes the actual input, so
canonical allocation does not imply that all inputs begin with zero. The online
stream reads generator/exclusion/dev metadata only; final-test rows are never
opened by bind_config(), OnlineBatchStream or make_dev().
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import torch

from alice.native.tokenizer import NativeTokenizer
from .checkpoint import write_json
from .text_task import encode_example

VERSION = "alice.m32.fresh-orbit-stream.v1"
PARTITION_VERSION = "reverse-complement-sha256-800-100-100.v1"
PARTITION_SALT = "alice-m32-orbit-partition-v1"
TOKENIZER_SHA256 = "e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc"
OPERATIONS = ("copy", "not", "reverse")
ONLINE_DATA_DEFAULTS = {
    "manifest_path": None, "tokenizer_path": None, "tokenizer_manifest_path": None,
    "manifest_sha256": None, "tokenizer_sha256": None,
    "tokenizer_manifest_sha256": None, "serialization_source_sha256": None,
    "stream_source_sha256": None, "max_samples": None, "dev_samples": None,
}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _bits(value):
    if not isinstance(value, str) or not value or set(value) - {"0", "1"}:
        raise ValueError("Expected a nonempty binary string")
    return value


def orbit_members(bits):
    bits = _bits(bits)
    complement = bits.translate(str.maketrans("01", "10"))
    return tuple(sorted({bits, bits[::-1], complement, complement[::-1]}))


def orbit_id(bits):
    return orbit_members(bits)[0]


def partition(bits, salt=PARTITION_SALT):
    canonical = orbit_id(bits)
    bucket = int(hashlib.sha256(f"{salt}:{canonical}".encode()).hexdigest(), 16) % 1000
    return "train" if bucket < 800 else "validation" if bucket < 900 else "test"


def oracle_answer(operation, bits):
    """Only an offline target/scoring oracle; never a runtime answer repair."""
    bits = _bits(bits)
    if operation == "copy":
        transformed = list(bits)
    elif operation == "not":
        transformed = [str(int(bit) ^ 1) for bit in bits]
    elif operation == "reverse":
        transformed = [bits[index] for index in range(len(bits) - 1, -1, -1)]
    else:
        raise ValueError("Unsupported M3.2 operation")
    return " ".join(transformed)


def prompt_for(operation, bits):
    if operation not in OPERATIONS:
        raise ValueError("Unsupported M3.2 operation")
    return f"TASK: {operation.upper()}\nINPUT: {' '.join(_bits(bits))}\nANSWER:"


def _spec(value):
    expected = {"version", "partition_version", "partition_salt", "seed", "operations", "train_lengths", "max_samples"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("Unknown online generator fields")
    if value["version"] != VERSION or value["partition_version"] != PARTITION_VERSION:
        raise ValueError("Online generator implementation/version differs")
    if not isinstance(value["partition_salt"], str) or not value["partition_salt"]:
        raise ValueError("Partition salt is missing")
    if type(value["seed"]) is not int or not 0 <= value["seed"] < 2**32:
        raise ValueError("Generator seed must be unsigned 32-bit")
    if type(value["max_samples"]) is not int or value["max_samples"] < 1:
        raise ValueError("Generator max_samples must be positive")
    lengths = value["train_lengths"]
    if (not isinstance(lengths, list) or not lengths
            or any(type(n) is not int or not 2 <= n <= 64 for n in lengths)
            or lengths != sorted(set(lengths))):
        raise ValueError("Generator lengths must be sorted distinct integers in2..64")
    operations = value["operations"]
    if (not isinstance(operations, list) or not operations
            or any(not isinstance(op, str) or op not in OPERATIONS for op in operations)
            or len(set(operations)) != len(operations)):
        raise ValueError("Invalid generator operations")
    return copy.deepcopy(value)


class OrbitScanner:
    """Constant-memory permutation scan; every raw candidate is visited once."""

    def __init__(self, length, seed, domain, salt, excluded=()):
        self.length, self.seed, self.domain, self.salt = length, seed, domain, salt
        self.excluded = frozenset(excluded)
        mask = (1 << length) - 1
        raw = hashlib.sha256(f"{VERSION}:{seed}:{domain}:{length}".encode()).digest()
        self.multiplier = (int.from_bytes(raw[:16], "big") | 1) & mask
        self.offset = int.from_bytes(raw[16:], "big") & mask
        self.cursor = 0

    def next(self, wanted_partition):
        if wanted_partition not in ("train", "validation", "test"):
            raise ValueError("Unknown orbit partition")
        while self.cursor < 1 << self.length:
            candidate = (self.multiplier * self.cursor + self.offset) & ((1 << self.length) - 1)
            self.cursor += 1
            canonical = f"{candidate:0{self.length}b}"
            members = orbit_members(canonical)
            if canonical != members[0] or canonical in self.excluded:
                continue
            if partition(canonical, self.salt) != wanted_partition:
                continue
            orientation = int(hashlib.sha256(f"orientation:{self.seed}:{canonical}".encode()).hexdigest(), 16)
            return members[orientation % len(members)]
        raise ValueError(f"Unique orbit capacity exhausted for length{self.length}; no examples are repeated")


def record_for(bits, operation, split, ordinal, train_lengths):
    canonical = orbit_id(bits)
    fingerprint = _identity({"version": VERSION, "bits": bits, "operation": operation, "split": split})[:16]
    regime = "seen_length" if len(bits) in train_lengths else "new_length"
    return {"id": f"m32-{split}-{ordinal:08d}-{fingerprint}", "split": split,
            "task": operation, "input_bits": bits, "orbit_id": canonical, "length": len(bits),
            "length_regime": regime, "distribution": regime, "language": "structured",
            "prompt": prompt_for(operation, bits), "answer": oracle_answer(operation, bits),
            "answer_origin": "independent_program_oracle_m32", "donor_generated": False,
            "generator_version": VERSION}


def _manifest(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("kind") != "alice_online_sft":
        raise ValueError("Expected frozen alice_online_sft manifest")
    _spec(value["generator"])
    return value


def _entry_path(manifest_path, entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
        raise ValueError("Missing manifest file entry")
    base = Path(manifest_path).resolve().parent
    path = (base / entry["path"]).resolve()
    if not path.is_relative_to(base) or not path.is_file() or digest(path) != entry.get("sha256"):
        raise ValueError("Frozen online data path/hash mismatch")
    return path


def _exclusions(path, manifest):
    source = _entry_path(path, manifest["exclusions"])
    values = json.loads(source.read_text())
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values) or values != sorted(set(values)):
        raise ValueError("Exclusion orbits must be a sorted distinct list")
    if any(orbit_id(bits) != bits for bits in values) or len(values) != manifest["exclusions"]["count"]:
        raise ValueError("Invalid exclusion orbit list")
    return frozenset(values)


def load_dev(path):
    manifest = _manifest(path)
    source = _entry_path(path, manifest["splits"]["validation"])
    excluded = _exclusions(path, manifest)
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if not rows or len(rows) != manifest["splits"]["validation"]["count"]:
        raise ValueError("Frozen dev count differs")
    seen = set()
    for row in rows:
        canonical = orbit_id(row["input_bits"])
        if (row.get("split") != "validation" or canonical in seen or canonical in excluded
                or partition(canonical, manifest["generator"]["partition_salt"]) != "validation"
                or row["task"] not in manifest["generator"]["operations"]
                or row["length"] not in manifest["generator"]["train_lengths"]
                or row["prompt"] != prompt_for(row["task"], row["input_bits"])
                or row["answer"] != oracle_answer(row["task"], row["input_bits"])):
            raise ValueError("Invalid dev record or orbit leakage")
        seen.add(canonical)
    return rows


def bind_config(value, native_vocab):
    if not isinstance(value, dict) or set(value) - set(ONLINE_DATA_DEFAULTS):
        raise ValueError("Unknown online_data fields")
    bound = {**ONLINE_DATA_DEFAULTS, **value}
    for key in ("manifest_path", "tokenizer_path"):
        if not isinstance(bound[key], str) or not Path(bound[key]).is_file():
            raise ValueError(f"online_data.{key} must name an existing local file")
        bound[key] = str(Path(bound[key]).resolve())
    if bound["tokenizer_manifest_path"] is None:
        bound["tokenizer_manifest_path"] = str(Path(bound["tokenizer_path"]).with_suffix(".manifest.json"))
    bound["tokenizer_manifest_path"] = str(Path(bound["tokenizer_manifest_path"]).resolve())
    sources = {"manifest_sha256": Path(bound["manifest_path"]),
               "tokenizer_sha256": Path(bound["tokenizer_path"]),
               "tokenizer_manifest_sha256": Path(bound["tokenizer_manifest_path"]),
               "serialization_source_sha256": Path(__file__).resolve().parents[1] / "alice/workspace/context.py",
               "stream_source_sha256": Path(__file__)}
    for key, source in sources.items():
        actual = digest(source)
        if bound[key] is not None and bound[key] != actual:
            raise ValueError(f"Frozen online_data.{key} differs")
        bound[key] = actual
    manifest = _manifest(bound["manifest_path"])
    if manifest["tokenizer_sha256"] != bound["tokenizer_sha256"]:
        raise ValueError("Online manifest tokenizer differs")
    tokenizer = NativeTokenizer(bound["tokenizer_path"], bound["tokenizer_manifest_path"])
    if tokenizer.vocab_size > native_vocab:
        raise ValueError("Online tokenizer exceeds native vocabulary")
    dev = load_dev(bound["manifest_path"])  # Deliberately never open final-test data.
    for key, actual in (("max_samples", manifest["generator"]["max_samples"]), ("dev_samples", len(dev))):
        if bound[key] is not None and bound[key] != actual:
            raise ValueError(f"Derived online_data.{key} differs")
        bound[key] = actual
    return bound


class OnlineBatchStream:
    def __init__(self, config):
        self.data = config["online_data"]
        if bind_config(self.data, config["native_model"]["vocab_size"]) != self.data:
            raise ValueError("Online source changed after config binding")
        self.manifest = _manifest(self.data["manifest_path"])
        self.spec = _spec(self.manifest["generator"])
        self.lengths = tuple(self.spec["train_lengths"])
        self.excluded = _exclusions(self.data["manifest_path"], self.manifest)
        self.batch_size = config["training"]["batch_size"]
        self.sequence_length = config["task"]["sequence_length"]
        self.sample_count = self.spec["max_samples"]
        self.tokenizer = NativeTokenizer(self.data["tokenizer_path"], self.data["tokenizer_manifest_path"])
        self.scanners = {n: OrbitScanner(n, self.spec["seed"], "online-train", self.spec["partition_salt"], self.excluded)
                         for n in self.lengths}
        self.identity = _identity({"online_data": self.data, "spec": self.spec,
                                   "batch_size": self.batch_size, "sequence_length": self.sequence_length})
        self.emitted_count = 0
        self.per_length_emitted = {n: 0 for n in self.lengths}
        self.last_batch_records = []

    def next_batch(self):
        if self.emitted_count + self.batch_size > self.sample_count:
            raise ValueError("The predeclared fresh online example budget is exhausted")
        # Atomic with respect to stream state: tokenization errors do not consume
        # examples. No global Python/Torch RNG is used by this generator.
        before = self.state_dict()
        rows, encoded = [], []
        try:
            for _ in range(self.batch_size):
                length = self.lengths[self.emitted_count % len(self.lengths)]
                operation = self.spec["operations"][(self.emitted_count // len(self.lengths)) % len(self.spec["operations"])]
                bits = self.scanners[length].next("train")
                row = record_for(bits, operation, "train", self.emitted_count, self.lengths)
                encoded.append(encode_example(self.tokenizer, row, self.sequence_length, "answer_only"))
                rows.append(row)
                self.emitted_count += 1
                self.per_length_emitted[length] += 1
        except BaseException:
            self.load_state_dict(before)
            raise
        self.last_batch_records = copy.deepcopy(rows)
        return torch.stack([x for x, _ in encoded]), torch.stack([y for _, y in encoded])

    def state_dict(self):
        return {"version": 1, "identity": self.identity, "emitted_count": self.emitted_count,
                "candidate_cursors": {str(n): self.scanners[n].cursor for n in self.lengths},
                "per_length_emitted": {str(n): self.per_length_emitted[n] for n in self.lengths}}

    def load_state_dict(self, state):
        expected = {"version", "identity", "emitted_count", "candidate_cursors", "per_length_emitted"}
        if not isinstance(state, dict) or set(state) != expected or state["version"] != 1 or state["identity"] != self.identity:
            raise ValueError("Online stream state format/source identity differs")
        emitted = state["emitted_count"]
        if type(emitted) is not int or not 0 <= emitted <= self.sample_count or emitted % self.batch_size:
            raise ValueError("Invalid online stream completed-example cursor")
        keys = {str(n) for n in self.lengths}
        if set(state["candidate_cursors"]) != keys or set(state["per_length_emitted"]) != keys:
            raise ValueError("Online stream length cursors differ")
        for index, n in enumerate(self.lengths):
            count = state["per_length_emitted"][str(n)]
            wanted = emitted // len(self.lengths) + int(index < emitted % len(self.lengths))
            cursor = state["candidate_cursors"][str(n)]
            if type(count) is not int or count != wanted or type(cursor) is not int or not 0 <= cursor <= 1 << n or cursor < count:
                raise ValueError("Invalid online scanner/per-length cursor")
            # A range-valid but rewound cursor could silently replay old inputs.
            # Replay only cheap pure generation, never tokenization or model work.
            scanner = OrbitScanner(n, self.spec["seed"], "online-train", self.spec["partition_salt"], self.excluded)
            for _ in range(count):
                scanner.next("train")
            if scanner.cursor != cursor:
                raise ValueError("Online candidate cursor does not match deterministic history")
        self.emitted_count = emitted
        self.per_length_emitted = {n: state["per_length_emitted"][str(n)] for n in self.lengths}
        for n in self.lengths:
            self.scanners[n].cursor = state["candidate_cursors"][str(n)]
        self.last_batch_records = []


def make_dev(config):
    data = config["online_data"]
    if bind_config(data, config["native_model"]["vocab_size"]) != data:
        raise ValueError("Online dev source changed")
    rows = load_dev(data["manifest_path"])
    tokenizer = NativeTokenizer(data["tokenizer_path"], data["tokenizer_manifest_path"])
    encoded = [encode_example(tokenizer, row, config["task"]["sequence_length"], "answer_only") for row in rows]
    return torch.stack([x for x, _ in encoded]), torch.stack([y for _, y in encoded]), rows


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))
    return digest(path)


def prepare_manifest(output_dir, *, tokenizer_hash=TOKENIZER_SHA256, seed=424242,
                     operations=("copy",), train_lengths=tuple(range(16, 28)), max_samples=19200,
                     dev_per_length=4, test_per_length=8, new_lengths=tuple(range(28, 32)),
                     new_test_per_length=16, excluded_orbits=(), exclusion_sources=()):
    output = Path(output_dir)
    if output.exists():
        raise ValueError("Frozen M3.2 output directory exists; choose a new stage/version")
    spec = _spec({"version": VERSION, "partition_version": PARTITION_VERSION,
                  "partition_salt": PARTITION_SALT, "seed": seed, "operations": list(operations),
                  "train_lengths": list(train_lengths), "max_samples": max_samples})
    if (not new_lengths or set(new_lengths) & set(train_lengths)
            or any(type(n) is not int or n < 2 or n > 64 for n in new_lengths)):
        raise ValueError("New test lengths must be distinct from training lengths")
    for count in (dev_per_length, test_per_length, new_test_per_length):
        if type(count) is not int or count < 1:
            raise ValueError("Holdout counts must be positive")
    excluded = sorted({orbit_id(bits) for bits in excluded_orbits})
    dev, test = [], []
    for split, rows, lengths, per_length in (
        ("validation", dev, train_lengths, dev_per_length),
        ("test", test, train_lengths, test_per_length),
        ("test", test, new_lengths, new_test_per_length),
    ):
        for length in lengths:
            scanner = OrbitScanner(length, seed, f"frozen-{split}", PARTITION_SALT, excluded)
            for index in range(per_length):
                bits = scanner.next(split)
                op = spec["operations"][index % len(spec["operations"])]
                rows.append(record_for(bits, op, split, len(rows), train_lengths))
    assert not {row["orbit_id"] for row in dev} & {row["orbit_id"] for row in test}
    assert all(len({row["orbit_id"] for row in rows}) == len(rows) for rows in (dev, test))
    output.mkdir(parents=True)
    write_json(output / "excluded_orbits.json", excluded)
    splits = {}
    for split, rows in (("validation", dev), ("test", test)):
        filename = f"{split}.jsonl"
        splits[split] = {"path": filename, "sha256": write_jsonl(output / filename, rows), "count": len(rows)}
    manifest = {"schema_version": 1, "kind": "alice_online_sft", "tokenizer_sha256": tokenizer_hash,
                "generator": spec, "splits": splits,
                "exclusions": {"path": "excluded_orbits.json", "sha256": digest(output / "excluded_orbits.json"),
                               "count": len(excluded), "sources": list(exclusion_sources)},
                "split_rule": "Entire reverse/complement orbit assigned by SHA256 bucket; operations do not affect partition",
                "input_orientation": "deterministic hash-selected member, not always lexicographically canonical",
                "freshness": "One canonical orbit per online record; no replay table or repeated orbit within a stage",
                "final_test_opened_by_training": False,
                "holdout_length_counts": {split: dict(sorted(Counter(row["length"] for row in rows).items()))
                                          for split, rows in (("validation", dev), ("test", test))}}
    write_json(output / "manifest.json", manifest)
    return manifest
