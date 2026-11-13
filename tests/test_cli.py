"""CPU command checks with temporary caller-owned, freshly randomized artifacts."""
from dataclasses import replace
import json

import pytest
import torch

from alice import cli
from alice.native import AliceNativeCore
from alice.native.generation import generate
from alice.native.tokenizer import NativeTokenizer, train_native_tokenizer


def test_info_is_allocation_free(capsys, monkeypatch):
    import alice.native
    def no_model(*args, **kwargs):
        raise AssertionError("info must not instantiate model weights")
    monkeypatch.setattr(alice.native, "AliceNativeCore", no_model)
    cli.main(["info"])
    info = json.loads(capsys.readouterr().out)
    assert info["parameters"] == 137_942_672
    assert info["config"]["layer_types"].count("kda") == 12
    assert info["config"]["layer_types"].count("gqa") == 4


def test_smoke_is_tiny_cpu_random_fixture(capsys):
    cli.main(["smoke"])
    result = json.loads(capsys.readouterr().out)
    assert result["random_fixture"] is True
    assert result["backend"] == "reference" and result["device"] == "cpu"
    assert result["parameters"] == cli.tiny_config().parameter_count()
    assert result["logits_shape"] == [1, 3, 64]
    assert 1 <= len(result["token_ids"]) <= 3
    assert result["stop_reason"] in {"eos", "stop", "max_new_tokens"}


@pytest.fixture
def own_artifacts(tmp_path):
    text = tmp_path / "owned-text.txt"
    text.write_text("Clouds pass over the copper hill.\n"
                    "Река отражает свет фонаря.\n"
                    "def combine(left, right):\n    return left + right\n", encoding="utf-8")
    tokenizer_path = tmp_path / "owned-tokenizer.json"
    train_native_tokenizer([text], tokenizer_path, vocab_size=320, min_frequency=1, fixture=True)
    tokenizer = NativeTokenizer(tokenizer_path)
    config = replace(cli.tiny_config(), vocab_size=320, max_position_embeddings=128)
    torch.manual_seed(71)
    model = AliceNativeCore(config).eval()
    config_path, weights_path = tmp_path / "owned-config.json", tmp_path / "owned-weights.pt"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    torch.save(model.state_dict(), weights_path)
    return model, tokenizer, config_path, tokenizer_path, weights_path


def generate_arguments(artifacts, prompt="Cloud above the hill."):
    _, _, config, tokenizer, weights = artifacts
    return ["generate", "--config", str(config), "--tokenizer", str(tokenizer),
            "--weights", str(weights), "--prompt", prompt, "--max-new-tokens", "3"]


def test_generation_complete_artifacts_matches_direct_and_escapes_literal_controls(own_artifacts, capsys, monkeypatch):
    model, tokenizer, *_ = own_artifacts
    prompt = "Cloud <|eos|> and <|answer|> above the hill."
    ids = [tokenizer.bos_token_id] + tokenizer.encode_user_text(prompt)
    assert not set(ids[1:]) & set(range(7))
    reserved = {0, 1, 3, 4, 5}
    valid = [index for index in range(tokenizer.vocab_size) if index not in reserved]
    expected = generate(model, torch.tensor([ids]), 3, valid_token_ids=valid)
    import alice.native.generation as generation
    real_generate = generation.generate
    captured = []
    def recording_generate(model, prefix, *args, **kwargs):
        captured.append(prefix.tolist())
        return real_generate(model, prefix, *args, **kwargs)
    monkeypatch.setattr(generation, "generate", recording_generate)
    cli.main(generate_arguments(own_artifacts, prompt))
    assert captured == [[ids]]
    assert capsys.readouterr().out == tokenizer.decode(expected.token_ids, skip_special_tokens=True) + "\n"


@pytest.mark.parametrize("bad_state", [{"model": {"nested": torch.zeros(1)}}, [torch.zeros(1)], {}])
def test_generation_rejects_non_state_dict(own_artifacts, bad_state, capsys):
    weights_path = own_artifacts[-1]
    torch.save(bad_state, weights_path)
    with pytest.raises(SystemExit) as error:
        cli.main(generate_arguments(own_artifacts))
    assert error.value.code == 2
    assert capsys.readouterr().err.startswith("alice: ")


@pytest.mark.parametrize("payload", [b"not a Torch checkpoint", b""])
def test_generation_rejects_corrupt_file_without_traceback(own_artifacts, payload, capsys):
    own_artifacts[-1].write_bytes(payload)
    with pytest.raises(SystemExit) as error:
        cli.main(generate_arguments(own_artifacts))
    assert error.value.code == 2
    assert capsys.readouterr().err.startswith("alice: ")


def test_generation_rejects_conflicting_tied_weights(own_artifacts, capsys):
    model = own_artifacts[0]
    state = {key: value.clone() for key, value in model.state_dict().items()}
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    torch.save(state, own_artifacts[-1])
    with pytest.raises(SystemExit) as error:
        cli.main(generate_arguments(own_artifacts))
    assert error.value.code == 2
    assert "tied" in capsys.readouterr().err.lower()
