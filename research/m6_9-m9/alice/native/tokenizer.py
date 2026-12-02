"""Train and load Alice's own byte-level BPE; no pretrained model artifacts.

The saved manifest fixes the vocabulary, reserved IDs and source digests before
language-model training. A small functional fixture does not yield a qualified
production vocabulary merely because requested_vocab_size is 32768.
"""
from __future__ import annotations

import codecs
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from training.checkpoint import atomic_write, write_json

SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
                  "<|think|>", "<|answer|>", "<|stop|>")
SPECIAL_IDS = {text: index for index, text in enumerate(SPECIAL_TOKENS)}


def _source_info(path: Path) -> dict:
    """Stream UTF-8 validation and a digest without loading the corpus into RAM."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            decoder.decode(chunk)
            digest.update(chunk)
            size += len(chunk)
    decoder.decode(b"", final=True)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": size,
            "declared_split": "train"}


def _manifest_path(path: Path) -> Path:
    return path.with_suffix(".manifest.json")


def train_native_tokenizer(files, output_path: str | Path, *, vocab_size: int = 32768,
                           min_frequency: int = 2, fixture: bool = False) -> dict:
    """Learn merges only from caller-provided local UTF-8 training files.

    File membership is the caller's declared train split, not an automatic
    guarantee that upstream documents contain no evaluation contamination.
    """
    if type(vocab_size) is not int or vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError("vocab_size must fit all 256 bytes and seven reserved tokens")
    if type(min_frequency) is not int or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")
    paths = sorted({Path(path).resolve() for path in files})
    if not paths:
        raise ValueError("At least one local training file is required")
    sources = [_source_info(path) for path in paths]
    if sum(source["bytes"] for source in sources) == 0:
        raise ValueError("Training corpus is empty")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.resolve() in paths or _manifest_path(output_path).resolve() in paths:
        raise ValueError("Tokenizer output must not overwrite a source corpus")
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    # Deliberately no normalizer: preserve case, code indentation and Unicode.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency,
                                  show_progress=False, special_tokens=list(SPECIAL_TOKENS),
                                  initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()))
    previous_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        tokenizer.train([str(path) for path in paths], trainer=trainer)
    finally:
        if previous_parallelism is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous_parallelism
    if [_source_info(path) for path in paths] != sources:
        raise ValueError("Training files changed while learning tokenizer merges")
    for text, token_id in SPECIAL_IDS.items():
        if tokenizer.token_to_id(text) != token_id:
            raise ValueError("Tokenizer trainer did not preserve declared reserved IDs")
    raw = tokenizer.to_str(pretty=True).encode("utf-8")
    manifest = {
        "schema_version": 1, "kind": "alice_native_byte_bpe", "library": "tokenizers",
        "library_version": importlib.metadata.version("tokenizers"), "library_license": "Apache-2.0",
        "requested_vocab_size": vocab_size, "actual_vocab_size": tokenizer.get_vocab_size(),
        "min_frequency": min_frequency, "special_tokens": SPECIAL_IDS,
        "normalization": "none", "lowercase": False, "byte_alphabet_size": 256,
        "pretokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": "ByteLevel", "trainer_parallelism": False, "declared_train_only": True,
        "source_files": sources, "tokenizer_sha256": hashlib.sha256(raw).hexdigest(),
        "fixture": bool(fixture), "language_quality_validated": False,
        "note": "Actual vocabulary is measured; this artifact is not a pretrained language model.",
    }
    atomic_write(output_path, lambda handle: handle.write(raw))
    write_json(_manifest_path(output_path), manifest)
    return manifest


class NativeTokenizer:
    """Immutable locally learned tokenizer with validated reserved IDs and digest."""

    def __init__(self, path: str | Path, manifest_path: str | Path | None = None):
        self.path = Path(path)
        manifest_path = Path(manifest_path) if manifest_path is not None else _manifest_path(self.path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = self.path.read_bytes()
        self.artifact_hash = hashlib.sha256(raw).hexdigest()
        if (self.manifest.get("schema_version") != 1
                or self.manifest.get("kind") != "alice_native_byte_bpe"
                or self.manifest.get("tokenizer_sha256") != self.artifact_hash):
            raise ValueError("Native tokenizer manifest/digest mismatch")
        if self.manifest.get("special_tokens") != SPECIAL_IDS or self.manifest.get("normalization") != "none":
            raise ValueError("Native tokenizer semantic profile differs from declared schema")
        self._tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        self.vocab_size = self._tokenizer.get_vocab_size()
        if self.vocab_size != self.manifest.get("actual_vocab_size"):
            raise ValueError("Native tokenizer vocabulary size differs from manifest")
        pipeline = json.loads(raw)
        if pipeline.get("normalizer") is not None:
            raise ValueError("Native tokenizer must not normalize the original text")
        for text, token_id in SPECIAL_IDS.items():
            if self._tokenizer.token_to_id(text) != token_id:
                raise ValueError("Native tokenizer reserved token ID mismatch")
        for name, token_id in zip(("pad", "bos", "eos", "unk", "think", "answer", "stop"), range(7)):
            setattr(self, f"{name}_token_id", token_id)
        # User text has no authority to introduce protocol/control IDs. Disable
        # added-token matching and remove reserved strings from this *encoding*
        # vocabulary, retaining the original byte/BPE IDs for lossless decoding.
        # The immutable tokenizer artifact and ordinary encode() remain intact.
        literal_pipeline = json.loads(raw)
        literal_pipeline["added_tokens"] = []
        literal_pipeline["post_processor"] = None
        literal_model = literal_pipeline["model"]
        literal_model["vocab"] = {text: index for text, index in literal_model["vocab"].items()
                                  if text not in SPECIAL_IDS}
        literal_model["unk_token"] = None
        vocabulary = literal_model["vocab"]
        merges = []
        for pair in literal_model["merges"]:
            left, right = pair if isinstance(pair, list) else pair.split(" ")
            if left in vocabulary and right in vocabulary and left + right in vocabulary:
                merges.append(pair)
        literal_model["merges"] = merges
        self._literal_tokenizer = Tokenizer.from_str(json.dumps(literal_pipeline))

    @classmethod
    def from_file(cls, path: str | Path, manifest_path: str | Path | None = None) -> "NativeTokenizer":
        return cls(path, manifest_path)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be text")
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        if add_bos:
            ids.insert(0, self.bos_token_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode_user_text(self, text: str) -> list[int]:
        """Encode untrusted literal text without producing reserved IDs0..6."""
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be text")
        ids = self._literal_tokenizer.encode(text, add_special_tokens=False).ids
        if any(index in SPECIAL_IDS.values() for index in ids):
            raise ValueError("Literal text unexpectedly produced a reserved token ID")
        return ids

    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        ids = list(ids)
        if any(type(index) is not int or not 0 <= index < self.vocab_size for index in ids):
            raise ValueError("Token IDs must be integers in the native vocabulary")
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
