"""Fresh explicit facts for M4.2; no final-test records enter training.

Recall keys are a keyed Feistel permutation of disjoint stage/split/ordinal
coordinates. Every fact key is new, except the intentionally paired eval
counterfactual. All sixteen values are scheduled equally independently of
the pseudorandom key, record order and target position.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random

import torch

from alice.native.tokenizer import NativeTokenizer
from .checkpoint import write_json
from .m32_stream import ONLINE_DATA_DEFAULTS, OrbitScanner, PARTITION_SALT, oracle_answer, prompt_for
from .text_task import encode_example

VERSION = "alice.m42.explicit-facts-stream.v1"
KIND = "alice_explicit_recall_online"
TOKENIZER_SHA256 = "e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc"
NAMESPACE = 131072
STAGES = ("a", "b")
SPLITS = ("train", "validation", "test")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _integer(seed, *parts):
    return int.from_bytes(hashlib.sha256(f"{VERSION}:{seed}:".encode()+repr(parts).encode()).digest(), "big")


def _spec(spec):
    fields = {"version", "seed", "stage", "key_bits", "max_samples", "replay_every", "replay_lengths"}
    if not isinstance(spec, dict) or set(spec) != fields or spec["version"] != VERSION:
        raise ValueError("Unknown explicit-fact generator version/fields")
    if spec["stage"] not in STAGES or type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**32:
        raise ValueError("Invalid explicit-fact stage/seed")
    if spec["key_bits"] != 20 or spec["replay_every"] != 8 or spec["replay_lengths"] != list(range(16, 28)):
        raise ValueError("Explicit-fact key/replay geometry differs")
    if type(spec["max_samples"]) is not int or not 128 <= spec["max_samples"] <= 32768 or spec["max_samples"] % 128:
        raise ValueError("Fresh sample budget must be a multiple of128 in128..32768")
    return copy.deepcopy(spec)


def fact_key(spec, split, ordinal, slot):
    """Six-round balanced Feistel: bijective 20-bit pseudorandom coordinates."""
    if split not in SPLITS or type(ordinal) is not int or not 0 <= ordinal < NAMESPACE//4 or not 0 <= slot < 4:
        raise ValueError("Fact coordinate outside its disjoint namespace")
    number = (STAGES.index(spec["stage"])*3+SPLITS.index(split))*NAMESPACE + ordinal*4+slot
    left, right = number >> 10, number & 1023
    for round_index in range(6):
        left, right = right, left ^ (_integer(spec["seed"], "key-feistel", round_index, right) & 1023)
    return f"{(left << 10) | right:020b}"


def spaced(bits):
    return " ".join(bits)


def recall_prompt(facts, query_key):
    title = "AUTHORIZED FACT:" if len(facts) == 1 else "AUTHORIZED FACTS:"
    lines = [title]
    for fact in facts:
        lines.extend(("KEY: "+spaced(fact["key"]), "VALUE: "+spaced(fact["value"])))
    lines.extend(("TASK: RECALL", "INPUT: "+spaced(query_key), "ANSWER:"))
    return "\n".join(lines)


def _target_position(spec, recall_ordinal, count):
    # A fresh permutation of a balanced position list for every16-value block.
    positions = [index % count for index in range(16)]
    random.Random(_integer(spec["seed"], "target-positions", spec["stage"], recall_ordinal//16)).shuffle(positions)
    return positions[recall_ordinal % 16]


def recall_record(spec, split, ordinal, recall_ordinal=None, *, counterfactual_variant=None):
    q = ordinal if recall_ordinal is None else recall_ordinal
    count = 1 if spec["stage"] == "a" else 1+(q//16)%4
    target = _target_position(spec, q, count)
    value = f"{(q*5 + 3) % 16:04b}"
    facts = [{"key":fact_key(spec, split, ordinal, slot),
              "value":f"{_integer(spec['seed'], 'distractor-value', spec['stage'], split, ordinal, slot) % 16:04b}"}
             for slot in range(count)]
    if counterfactual_variant == 1:
        value = value.translate(str.maketrans("01", "10"))
    facts[target]["value"] = value
    query = facts[target]["key"]
    identifier = f"m42-{spec['stage']}-{split}-{ordinal:07d}"
    row = {"id":identifier, "split":split, "task":"recall", "stage":spec["stage"],
           "facts":facts, "query_key":query, "target_position":target, "fact_count":count,
           "value":value, "answer":spaced(value), "prompt":recall_prompt(facts, query),
           "generator_version":VERSION, "answer_origin":"programmatic_fact_oracle", "replay":False}
    if counterfactual_variant is not None:
        row.update(id=identifier+f"-cf{counterfactual_variant}", counterfactual_pair_id=identifier,
                   counterfactual_variant=counterfactual_variant)
    return row


class _Replay:
    def __init__(self, spec):
        self.spec = spec
        self.scanners = {length:OrbitScanner(length, spec["seed"], "m42-global-replay", PARTITION_SALT)
                         for length in spec["replay_lengths"]}
        self.cache = {length:[] for length in self.scanners}

    def record(self, ordinal):
        # Reserved global ordinal intervals make all M4.2 replay orbits unique
        # across stages. m32's train partition keeps old held-out orbits out.
        r = ordinal+STAGES.index(self.spec["stage"])*4096
        operation = ("copy", "not", "reverse")[r % 3]
        length = 16+(r//3)%12
        index = (r//36)*3+r%3
        cache = self.cache[length]
        while len(cache) <= index:
            cache.append(self.scanners[length].next("train"))
        bits = cache[index]
        return {"id":f"m42-{self.spec['stage']}-replay-{ordinal:07d}", "split":"train",
                "task":operation, "stage":self.spec["stage"], "replay":True,
                "input_bits":bits, "length":length, "length_regime":"seen_length",
                "prompt":prompt_for(operation,bits), "answer":oracle_answer(operation,bits),
                "answer_origin":"programmatic_replay_oracle", "generator_version":VERSION}


def train_record(spec, ordinal, replay=None):
    if type(ordinal) is not int or not 0 <= ordinal < spec["max_samples"]:
        raise ValueError("Training ordinal exceeds the frozen fresh budget")
    if ordinal % 8 == 7:
        return (replay or _Replay(spec)).record(ordinal//8)
    return recall_record(spec, "train", ordinal, ordinal-ordinal//8)


def _manifest(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value,dict) or value.get("kind") != KIND or value.get("schema_version") != 1:
        raise ValueError("Expected frozen explicit-fact online manifest")
    _spec(value["generator"])
    return value


def _entry(path, entry):
    base = Path(path).resolve().parent
    source = (base/entry["path"]).resolve()
    if not source.is_relative_to(base) or not source.is_file() or digest(source) != entry["sha256"]:
        raise ValueError("Frozen explicit-fact path/hash mismatch")
    return source


def load_dev(path):
    manifest = _manifest(path)
    source = _entry(path, manifest["splits"]["validation"])
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["splits"]["validation"]["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Explicit-fact dev IDs/count differ")
    for index, row in enumerate(rows):
        expected = recall_record(manifest["generator"], "validation", index//2,
                                 counterfactual_variant=index%2)
        if row != expected:
            raise ValueError("Explicit-fact dev differs from frozen deterministic oracle")
    return rows


def bind_config(value, native_vocab):
    if not isinstance(value,dict) or set(value)-set(ONLINE_DATA_DEFAULTS):
        raise ValueError("Unknown explicit-fact online_data fields")
    bound = {**ONLINE_DATA_DEFAULTS, **value}
    for key in ("manifest_path", "tokenizer_path"):
        if not isinstance(bound[key],str) or not Path(bound[key]).is_file():
            raise ValueError(f"online_data.{key} must name an existing file")
        bound[key] = str(Path(bound[key]).resolve())
    if bound["tokenizer_manifest_path"] is None:
        bound["tokenizer_manifest_path"] = str(Path(bound["tokenizer_path"]).with_suffix(".manifest.json"))
    bound["tokenizer_manifest_path"] = str(Path(bound["tokenizer_manifest_path"]).resolve())
    sources = {"manifest_sha256":Path(bound["manifest_path"]), "tokenizer_sha256":Path(bound["tokenizer_path"]),
               "tokenizer_manifest_sha256":Path(bound["tokenizer_manifest_path"]),
               "serialization_source_sha256":Path(__file__).resolve().parents[1]/"alice/workspace/context.py",
               "stream_source_sha256":Path(__file__)}
    for key, source in sources.items():
        actual = digest(source)
        if bound[key] is not None and bound[key] != actual:
            raise ValueError(f"Frozen online_data.{key} differs")
        bound[key] = actual
    manifest = _manifest(bound["manifest_path"])
    tokenizer = NativeTokenizer(bound["tokenizer_path"], bound["tokenizer_manifest_path"])
    if tokenizer.artifact_hash != manifest["tokenizer_sha256"] or tokenizer.vocab_size > native_vocab:
        raise ValueError("Explicit-fact tokenizer hash/vocabulary differs")
    dev = load_dev(bound["manifest_path"])  # Never read test here.
    for key, actual in (("max_samples",manifest["generator"]["max_samples"]),("dev_samples",len(dev))):
        if bound[key] is not None and bound[key] != actual:
            raise ValueError(f"Derived online_data.{key} differs")
        bound[key] = actual
    return bound


class OnlineBatchStream:
    def __init__(self, config):
        self.data = config["online_data"]
        if bind_config(self.data,config["native_model"]["vocab_size"]) != self.data:
            raise ValueError("Explicit-fact sources changed after binding")
        self.manifest = _manifest(self.data["manifest_path"])
        self.spec = self.manifest["generator"]
        self.batch_size = config["training"]["batch_size"]
        self.sequence_length = config["task"]["sequence_length"]
        self.sample_count = self.spec["max_samples"]
        self.tokenizer = NativeTokenizer(self.data["tokenizer_path"],self.data["tokenizer_manifest_path"])
        self.identity = _identity({"data":self.data,"batch_size":self.batch_size,"sequence_length":self.sequence_length})
        self.emitted_count = 0
        self.last_batch_records = []
        self.replay = _Replay(self.spec)

    def next_batch(self):
        if self.emitted_count+self.batch_size > self.sample_count:
            raise ValueError("The predeclared fresh explicit-fact budget is exhausted")
        rows = [train_record(self.spec,n,self.replay) for n in range(self.emitted_count,self.emitted_count+self.batch_size)]
        encoded = [encode_example(self.tokenizer,row,self.sequence_length,"answer_only") for row in rows]
        self.emitted_count += self.batch_size
        self.last_batch_records = copy.deepcopy(rows)
        return torch.stack([x for x,_ in encoded]),torch.stack([y for _,y in encoded])

    def state_dict(self):
        return {"version":1,"identity":self.identity,"emitted_count":self.emitted_count}

    def load_state_dict(self,state):
        if (not isinstance(state,dict) or set(state)!={"version","identity","emitted_count"}
                or state["version"]!=1 or state["identity"]!=self.identity
                or type(state["emitted_count"]) is not int or not 0 <= state["emitted_count"] <= self.sample_count
                or state["emitted_count"] % self.batch_size):
            raise ValueError("Explicit-fact stream state/identity/cursor differs")
        self.emitted_count = state["emitted_count"]
        self.last_batch_records = []


def make_dev(config):
    data = config["online_data"]
    if bind_config(data,config["native_model"]["vocab_size"]) != data:
        raise ValueError("Explicit-fact dev source changed")
    rows = load_dev(data["manifest_path"])
    tokenizer = NativeTokenizer(data["tokenizer_path"],data["tokenizer_manifest_path"])
    encoded = [encode_example(tokenizer,row,config["task"]["sequence_length"],"answer_only") for row in rows]
    return torch.stack([x for x,_ in encoded]),torch.stack([y for _,y in encoded]),rows


def prepare_manifest(output_dir, *, stage="a", tokenizer_hash=TOKENIZER_SHA256,
                     seed=42424242, max_samples=None, dev_samples=128, test_samples=256):
    output = Path(output_dir)
    if output.exists():
        raise ValueError("Frozen explicit-fact directory exists; choose a new version")
    if max_samples is None:
        max_samples = 12800 if stage == "a" else 25600
    spec = _spec({"version":VERSION,"seed":seed,"stage":stage,"key_bits":20,"max_samples":max_samples,
                  "replay_every":8,"replay_lengths":list(range(16,28))})
    minimum = 32 if stage == "a" else 128
    if any(type(n) is not int or n < minimum or n % minimum for n in (dev_samples,test_samples)):
        raise ValueError("Holdouts must cover all16 values/fact counts in complete counterfactual pairs")
    output.mkdir(parents=True)
    splits = {}
    for split,count in (("validation",dev_samples),("test",test_samples)):
        examples = [recall_record(spec,split,n//2,counterfactual_variant=n%2) for n in range(count)]
        path = output/f"{split}.jsonl"
        path.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in examples))
        splits[split] = {"path":path.name,"sha256":digest(path),"count":count,
                         "value_counts":dict(sorted(Counter(r["value"] for r in examples).items())),
                         "fact_counts":dict(sorted(Counter(r["fact_count"] for r in examples).items()))}
    manifest = {"schema_version":1,"kind":KIND,"generator":spec,"splits":splits,
                "tokenizer_sha256":tokenizer_hash,"final_test_opened_by_training":False,
                "split_rule":"Bijective20-bitFeistel over disjoint stage/split/example/fact-slot namespaces; onlyevalcounterfactualpairssharekeys",
                "freshness":"Newrecordperordinal, no replaytable; one-in-eight fresh transform replay, remainingtargetvalues exactlybalanced overfullbudget",
                "value_split_scope":"All16valuesrequiredintrain/dev/test; complete key/value/fact-set/order combinationsandkeysareheldout, notvaluevocabulary",
                "counterfactual_rule":"Twoevalrows sharekeys/order/query; queriedvaluecomplemented, otherfactsidentical",
                "replay_split_rule":"M3.2train orbitpartition, distinct deterministic orbitcoordinates acrossM4.2stages"}
    write_json(output/"manifest.json",manifest)
    return manifest
