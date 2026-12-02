import json

import pytest
from safetensors.torch import load_file
import torch

from alice.runtime import m9_provenance as provenance


class Features:
    def __init__(self, value):
        self.value = value
        self.rows = []

    def features(self, rows):
        self.rows.extend(rows)
        return torch.tensor([[self.value]])


def test_speech_act_veto_requires_original_span_and_scores_the_normalized_claim():
    features = Features(.5)
    verify = provenance.Verifier(features, {"weight": torch.tensor([2.]), "bias": torch.tensor([-1.])}, 0.)
    assert verify.accepts("Ты живёшь в Твери", "place", "Твери", "Тверь")
    assert features.rows == [{"text": "Ты живёшь в Твери", "domain": "place", "value": "Тверь"}]
    assert not verify.accepts("Ты живёшь в Твери", "place", "Томске", "Томск")
    assert not verify.accepts("Ты живёшь в Твери", "unqualified", "Твери", "Тверь")
    assert len(features.rows) == 1
    features.value = .4
    assert not verify.accepts("Ты живёшь в Твери", "place", "Твери", "Тверь")


def test_missing_or_altered_speech_act_release_is_detected(tmp_path, monkeypatch):
    (tmp_path / "release.json").write_text(json.dumps({"threshold": -1e6}))
    monkeypatch.setattr(provenance, "CONFIG", tmp_path)
    with pytest.raises(ValueError, match="release"):
        provenance.release()


def test_speech_act_head_matches_the_frozen_manifest():
    manifest = provenance.release()
    path = provenance.CONFIG / "head.safetensors"
    assert provenance.digest(path) == manifest["head_sha256"]
    head = load_file(str(path))
    assert head["weight"].shape == (manifest["feature_width"],)
    assert head["bias"].shape == (1,)
    assert all(torch.isfinite(tensor).all() for tensor in head.values())
