from threading import RLock
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from alice.memory.m72_reader import QueryReader, question_features


class CharacterTokenizer:
    def __call__(self, texts, **_):
        width = max(len(t) for t in texts)
        ids, mask, offsets = [], [], []
        for text in texts:
            n = len(text)
            ids.append([ord(c) for c in text] + [0] * (width - n))
            mask.append([1] * n + [0] * (width - n))
            offsets.append([(i, i + 1) for i in range(n)] + [(0, 0)] * (width - n))
        return BatchEncoding({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask),
                              "offset_mapping": torch.tensor(offsets)})


@pytest.mark.parametrize("style", ("baseline", "semantic", "hybrid", "factor"))
def test_query_vectors_do_not_depend_on_batch_padding(style):
    def model(input_ids, position_ids, **_):
        hidden = torch.stack([input_ids, position_ids + 1], dim=-1).float()
        return SimpleNamespace(hidden_states=[hidden] * 29)
    core = SimpleNamespace(tokenizer=CharacterTokenizer(), device="cpu", _execution_lock=RLock(),
                           model=SimpleNamespace(model=model),
                           render_prompt=lambda system, question: system + "\n" + question + "\nAnswer:")
    together = question_features(core, ["Цвет?", "У кого был первый значок?"], style)
    alone = question_features(core, ["Цвет?"], style)
    torch.testing.assert_close(together[0], alone[0])
    assert not torch.equal(together[0], together[1])


def test_reader_can_only_emit_legal_domain_operation_pairs():
    d = torch.tensor([[1., 3., -2., -3., 0., 0.], [4., 2., -2., -3., 0., 2.]])
    t = torch.tensor([[2., 1., 0., 0., 0.], [1., 0., 0., 0., 10.]])
    assert [index.tolist() for index in QueryReader.decisions(d, t)] == [[1, 5], [0, 4]]


@pytest.mark.parametrize("style", ("baseline", "hybrid", "factor"))
def test_roundtrip_reader_is_frozen(tmp_path, style):
    reader = QueryReader(feature_dim=128, width=16, feature_style=style).eval()
    path = tmp_path / "reader.safetensors"
    reader.save(path)
    loaded = QueryReader.load(path)
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())
    x = torch.randn(3, reader.center.numel())
    for actual, expected in zip(loaded(x), reader(x), strict=True):
        torch.testing.assert_close(actual, expected)
