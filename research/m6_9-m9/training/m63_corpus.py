"""M6.3 append-only union over the immutable qualified M6.2 training view."""
from __future__ import annotations
from bisect import bisect_right
import json
from pathlib import Path

from training.m50_corpus import TOKENIZER_SHA256
from training.m51_corpus import sha
from training.m61_corpus import LazySegment
from training.m62_corpus import M62Corpus, checked_ref

ROOT = Path(__file__).resolve().parents[1]
KIND = "alice.m63.large-corpus.v1"
PARENT_PATH = "data/m6_2/recovery-v1/final/manifest.json"
PARENT_SHA = "bebd8b7190c85dba41d42ad4f8b82b9413a9ea62e6573ac61281c65dcb28ae57"


class M63Corpus:
    def __init__(self, root, split="train", *, allow_closed_test=False, allow_unqualified=False):
        if split not in ("train", "validation", "test") or split == "test" and not allow_closed_test:
            raise PermissionError("Unknown or closed corpus role")
        literal = Path(root).absolute()
        if literal.is_dir():
            literal /= "manifest.json"
        self.manifest_path = literal.resolve()
        if self.manifest_path != literal or not self.manifest_path.is_relative_to(ROOT/"data/m6_3"):
            raise ValueError("Unaliased M6.3 manifest path required")
        self.manifest_sha256 = sha(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        m = self.manifest
        if m.get("kind") != KIND or m.get("tokenizer_sha256") != TOKENIZER_SHA256:
            raise ValueError("Incompatible M6.3 corpus/tokenizer")
        if not m.get("qualified") and not allow_unqualified:
            raise ValueError("M6.3 candidates have not passed independent qualification")
        parent = m["parent_manifest"]
        if parent["path"] != PARENT_PATH or parent["sha256"] != PARENT_SHA:
            raise ValueError("Immutable M6.2 parent pin differs")
        if m.get("qualified"):
            proof = json.loads(checked_ref(m["qualification"]).read_text())
            pending = json.loads(checked_ref(proof["pending_manifest"]).read_text())
            pending.update(qualified=True, qualification=m["qualification"])
            if not proof.get("passed") or pending != m or proof["actual_unique_train_targets"] != m["unique_train_targets"]:
                raise ValueError("M6.3 qualification does not bind this exact manifest")
        self.parent = M62Corpus(checked_ref(parent), split=split, allow_closed_test=allow_closed_test)
        self.segments = [LazySegment(checked_ref(ref), split, allow_closed_test=allow_closed_test) for ref in m["new_segments"]]
        self.ends = [len(self.parent)]
        for segment in self.segments:
            self.ends.append(self.ends[-1]+len(segment))
        self.sequence_length, self.split = 1024, split
        self.info = dict(total_actual_targets=self.parent.info["total_actual_targets"]+
                         sum(segment.info["total_actual_targets"] for segment in self.segments),
                         windows=self.ends[-1], finite_nonrepeating=True, document_local=True)
        if split == "train" and self.info["total_actual_targets"] != m["unique_train_targets"]:
            raise ValueError("Actual M6.3 finite training targets differ")

    def __len__(self):
        return self.ends[-1]

    def window(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        origin = bisect_right(self.ends, index)
        if origin == 0:
            result = self.parent.window(index)
        else:
            result = self.segments[origin-1].window(index-self.ends[origin-1])
        result["meta"].update(window_index=index, m63_origin=origin)
        return result

    def iter_window_metadata(self):
        if self.split != "train":
            raise PermissionError("Train-only scheduling metadata")
        # M6.2's frozen reader predates the LazySegment reduced-row contract;
        # its corrected runner resolves original leaves without touching text.
        from scripts.integrate_m62_sampler_v2 import sampler_window_metadata
        yield from sampler_window_metadata(self.parent)
        for origin, segment in enumerate(self.segments):
            for i in range(len(segment)):
                no, _, count = map(int, segment.windows[i])
                row = segment.connection.execute("SELECT domain FROM documents WHERE doc_no=?", (no,)).fetchone()
                if row is None or row[0] not in ("ru", "en", "code") or not 1 <= count <= 1024:
                    raise ValueError("M6.3 original window metadata differs")
                yield dict(window_index=self.ends[origin]+i, domain=row[0], target_count=count)
