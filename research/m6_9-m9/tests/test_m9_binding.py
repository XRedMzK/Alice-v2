import hashlib
import json

from safetensors.torch import load_file
import torch

from alice.runtime import m9_provenance as provenance


def test_binding_release_is_pinned_to_the_primary_encoder_and_weight_shape():
    payload = (provenance.BINDING_CONFIG / "release.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == provenance.BINDING_RELEASE_SHA256
    release = json.loads(payload)
    assert release["primary_manifest_sha256"] == provenance.RELEASE_SHA256
    weights = provenance.BINDING_CONFIG / "head.safetensors"
    assert provenance.digest(weights) == release["head_sha256"]
    state = load_file(str(weights))
    assert state["weight"].shape == (release["feature_width"],)
    assert state["bias"].shape == (1,)


def test_binding_veto_scores_the_original_span_with_the_fixed_secondary_head():
    class Source:
        def __init__(self):
            self.calls = []

        def features(self, rows, *, binding=False):
            self.calls.append((rows, binding))
            return torch.tensor([[.75]])

    encoder = Source()
    params = {"bias": torch.tensor([0.]), "weight": torch.tensor([1.])}
    verifier = provenance.Verifier(encoder, params, .9, secondary=(params, .7))
    assert verifier.accepts_secondary("Ты живёшь в Твери", "place", "Твери", "Тверь")
    assert encoder.calls == [([{"text": "Ты живёшь в Твери", "domain": "place",
                               "span": "Твери", "value": "Тверь"}], True)]
    assert not verifier.accepts_secondary("Ты живёшь в Твери", "place", "Томске", "Томск")
    assert len(encoder.calls) == 1
