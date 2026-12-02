import torch

from alice.memory.m72_codec import EventCodec, EventStream


def test_associative_read_depends_on_real_continuation_and_event_local_weights():
    codec = EventCodec(16, 8, 8, 137)
    embeds = torch.randn(5, 16, generator=torch.Generator().manual_seed(77))
    cues = codec.teacher_addresses(embeds[:3])
    targets = torch.tensor([-1., -1., -1., 1.])
    boundary = cues.T @ torch.linalg.solve(cues @ cues.T, targets)
    bank = {"domains": torch.tensor([1, 2, 1]), "boundary": boundary.repeat(3, 1),
            "weights": torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(99))}
    assert codec.select(bank, "name", "previous") == [0]
    assert codec.select(bank, "name", "current") == [2]
    assert codec.select(bank, None, "ordinary") == []
    stream = EventStream(codec, bank, codec.select(bank, "name", "timeline"))
    other = EventStream(codec, bank, [0])
    stream.observe(embeds[0])
    other.observe(embeds[3])
    assert not torch.allclose(stream.delta(), other.delta())
    for token in embeds[1:3]:
        stream.observe(token)
    assert stream.separating
    stream.observe(embeds[4])
    assert stream.index == 1
    for token in embeds[:3]:
        stream.observe(token)
    assert stream.finished


def test_empty_state_size_and_read_code_are_independent_of_value_vocabulary():
    codec = EventCodec(16, 8, 4, 113)
    assert codec.empty()["weights"].shape == (0, 8, 4)
    assert codec.empty()["boundary"].shape == (0, 8)
    assert codec.empty()["domains"].shape == (0,)
    assert codec.residual(codec.start, torch.zeros(8, 4)).shape == (16,)


def test_offline_write_reads_the_observed_value_from_raw_text():
    from training.m72_write import decode_observation
    import pytest
    assert decode_observation("Теперь ты любишь мороженое.") == ("preference", "мороженое")
    assert decode_observation("Имя твоего кота — Кузя") == ("name", "Кузя")
    with pytest.raises(ValueError):
        decode_observation("Что ты любишь сейчас?")
