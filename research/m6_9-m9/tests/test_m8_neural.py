from types import SimpleNamespace

import pytest
import torch
from torch import nn

from alice.memory.m72_codec import EventCodec
from alice.memory.m8_neural import MixedEventStream, bind_fast, empty_fast, event_ids


class Tokenizer:
    all_special_ids = [0]

    def encode(self, value, add_special_tokens=False):
        return [int(i) for i in value.split()]


def toy_core():
    embed = nn.Embedding(12, 20)
    return SimpleNamespace(device="cpu", tokenizer=Tokenizer(), model=SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed), lm_head=embed))


def toy_write(core, codec, domain, value, limit):
    ids = event_ids(core, value, limit)
    cues = codec.teacher_addresses(core.model.model.embed_tokens(ids))
    directions = torch.nn.functional.normalize(core.model.lm_head.weight[ids], dim=1)
    return bind_fast(cues, directions, domain)


def test_one_step_write_binds_observation_to_emitted_token_cues():
    torch.manual_seed(17)
    core, codec = toy_core(), EventCodec(20, 12, 8, 313)
    long = codec.empty()
    fast = toy_write(core, codec, "name", "8 2 8 6", 8)
    assert long["weights"].shape == (0, 12, 8)
    assert fast["weights"].shape == (1, 12, 20)
    stream = MixedEventStream(codec, long, fast, [0])
    head = torch.nn.functional.normalize(core.model.lm_head.weight, dim=1)
    actual = []
    for _ in range(8):
        token = (head @ stream.delta()).argmax()
        actual.append(token.item())
        stream.observe(core.model.model.embed_tokens(token))
        if stream.finished:
            break
    assert actual == [8, 2, 8, 6]
    assert torch.equal(stream.delta(), codec.boundaries[1])


def test_timeline_crosses_from_compressed_to_hidden_weights_after_separator():
    core, codec = toy_core(), EventCodec(20, 12, 8, 937)
    first = toy_write(core, codec, "place", "5", 4)
    second = toy_write(core, codec, "place", "7", 4)
    long = {"weights": torch.randn(1, 12, 8), "boundary": first["boundary"], "domains": first["domains"]}
    stream = MixedEventStream(codec, long, second, [0, 1])
    assert torch.allclose(stream.delta(), codec.residual(codec.start, long["weights"][0]))
    stream.observe(core.model.model.embed_tokens(torch.tensor(5)))
    assert torch.equal(stream.delta(), codec.boundaries[0])
    stream.observe(core.model.model.embed_tokens(torch.tensor(3)))
    assert torch.equal(stream.delta(), codec.start @ second["weights"][0])
    stream.observe(core.model.model.embed_tokens(torch.tensor(7)))
    assert stream.finished


@pytest.mark.parametrize("text", ["", "0", "1 1 1 1 1"])
def test_fast_input_contract(text):
    codec = EventCodec(20, 12, 8, 8)
    assert empty_fast(codec, 20)["weights"].shape == (0, 12, 20)
    with pytest.raises(ValueError):
        event_ids(toy_core(), text, 4)
