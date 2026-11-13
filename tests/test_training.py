"""Fresh tiny synthetic CPU fixtures; no model artifacts or outside documents."""
import random

import numpy as np
import pytest
import torch
from torch import nn

from training import DocumentBatchStream, Trainer, TrainingConfig
from training.checkpoint import atomic_write, load_checkpoint


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(29, 8)
        self.dropout = nn.Dropout(.2)
        self.head = nn.Linear(8, 29)

    def forward(self, inputs):
        scale = .9 + .05 * random.random() + .05 * np.random.random()
        return self.head(self.dropout(self.embedding(inputs))) * scale


def stream():
    generator = torch.Generator().manual_seed(7901)
    return DocumentBatchStream([torch.randint(1, 29, (17,), generator=generator)
                                for _ in range(8)], sequence_length=4, batch_size=2)


def trainer():
    return Trainer(TinyModel(), TrainingConfig(total_steps=4, learning_rate=.002,
                                              warmup_steps=1, gradient_accumulation=2), stream())


def test_document_local_windows_exhaust_without_replacement():
    batches = DocumentBatchStream([[3, 4, 5, 6, 7, 8], [11, 12, 13]], 3, 2)
    first = batches.next_batch()
    assert first["input_ids"].tolist() == [[3, 4, 5], [6, 7, 0]]
    assert first["labels"].tolist() == [[4, 5, 6], [7, 8, -100]]
    cursor = batches.state_dict()
    tail = batches.next_batch()
    assert tail["labels"].tolist() == [[12, 13, -100]]
    with pytest.raises(StopIteration):
        batches.next_batch()
    batches.load_state_dict(cursor)
    assert torch.equal(batches.next_batch()["labels"], tail["labels"])
    other = DocumentBatchStream([[3, 4, 5, 6, 7, 9], [11, 12, 13]], 3, 2)
    with pytest.raises(ValueError, match="identity"):
        other.load_state_dict(cursor)


def test_full_resume_is_exact_including_optimizer_rng_and_data_cursor(tmp_path):
    random.seed(47)
    np.random.seed(48)
    torch.manual_seed(49)
    uninterrupted = trainer()
    first = uninterrupted.fit(2)
    path = tmp_path / "local-runtime-checkpoint.pt"
    uninterrupted.save(path)
    assert load_checkpoint(path)["global_step"] == 2
    tail = uninterrupted.fit()
    expected = {name: tensor.detach().clone() for name, tensor in uninterrupted.model.state_dict().items()}
    next_draws = random.random(), float(np.random.random()), torch.rand(3)
    resumed = trainer()  # Constructor consumes CPU RNG; resume must restore it.
    resumed.resume(path)
    actual_tail = resumed.fit()
    assert [row["loss"] for row in actual_tail] == [row["loss"] for row in tail]
    for name, value in expected.items():
        assert torch.equal(resumed.model.state_dict()[name], value)
    assert resumed.stream.state_dict() == uninterrupted.stream.state_dict()
    assert resumed.supervised_tokens == uninterrupted.supervised_tokens
    assert random.random() == next_draws[0]
    assert float(np.random.random()) == next_draws[1]
    assert torch.equal(torch.rand(3), next_draws[2])
    assert first[0]["supervised_tokens"] > 0
    assert first[0]["processed_positions"] >= first[0]["supervised_tokens"]
    assert actual_tail[-1]["learning_rate"] < first[-1]["learning_rate"]
    with pytest.raises(StopIteration, match="budget"):
        resumed.step()


def test_failed_atomic_save_keeps_previous_file(tmp_path):
    destination = tmp_path / "state.bin"
    destination.write_bytes(b"previous")
    def broken(handle):
        handle.write(b"incomplete")
        raise OSError("injected disk write failure")
    with pytest.raises(OSError, match="injected"):
        atomic_write(destination, broken)
    assert destination.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [destination]


def test_exhausted_accumulation_does_not_commit_cursor_or_weights():
    model = TinyModel()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    batches = DocumentBatchStream([[2, 7, 3]], 4, 1)
    engine = Trainer(model, TrainingConfig(2, gradient_accumulation=2), batches)
    with pytest.raises(StopIteration):
        engine.step()
    assert batches.cursor == 0 and engine.global_step == 0
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_resume_rejects_different_schedule(tmp_path):
    engine = trainer()
    engine.save(tmp_path / "state.pt")
    altered = Trainer(TinyModel(), TrainingConfig(5), stream())
    with pytest.raises(ValueError, match="schedule"):
        altered.resume(tmp_path / "state.pt")


class UnsupportedCheckpointObject:
    pass


def test_checkpoint_loader_never_falls_back_to_unrestricted_pickle(tmp_path):
    path = tmp_path / "unsupported.pt"
    torch.save({"format_version": 1, "unsupported": UnsupportedCheckpointObject()}, path)
    with pytest.raises(Exception, match="Weights only load failed|Unsupported global"):
        load_checkpoint(path)


def test_cpu_bf16_step_and_failed_step_requires_resume(tmp_path):
    engine = Trainer(TinyModel(), TrainingConfig(total_steps=2, bf16=True), stream())
    engine.save(tmp_path / "before.pt")
    metrics = engine.step()
    assert np.isfinite(metrics["loss"])
    engine.model.forward = lambda inputs: torch.full((*inputs.shape, 29), float("nan"), requires_grad=True)
    with pytest.raises(FloatingPointError):
        engine.step()
    with pytest.raises(RuntimeError, match="Previous step failed"):
        engine.step()
    with pytest.raises(RuntimeError, match="successfully completed"):
        engine.save(tmp_path / "broken.pt")
    engine.resume(tmp_path / "before.pt")
    assert engine.global_step == 0
