"""A tiny synthetic CPU checkpoint example; it does not train AliceNativeCore.

Run: python examples/checkpoint_resume.py
All runtime checkpoint files live in an automatically removed temporary folder.
"""
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import nn

from training import DocumentBatchStream, Trainer, TrainingConfig


class ExampleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(8, 32)

    def forward(self, tokens):
        return self.head(self.dropout(self.embedding(tokens)))


def make_stream():
    generator = torch.Generator().manual_seed(913)
    documents = [torch.randint(1, 32, (13,), generator=generator) for _ in range(4)]
    return DocumentBatchStream(documents, sequence_length=4, batch_size=2)


def main():
    torch.set_num_threads(1)
    random.seed(101)
    np.random.seed(102)
    torch.manual_seed(103)
    config = TrainingConfig(total_steps=4, warmup_steps=1, learning_rate=.002)
    uninterrupted = Trainer(ExampleModel(), config, make_stream())
    uninterrupted.fit(2)
    with tempfile.TemporaryDirectory(prefix="alice-checkpoint-example-") as directory:
        checkpoint = Path(directory) / "runtime.pt"
        uninterrupted.save(checkpoint)
        uninterrupted.fit()
        resumed = Trainer(ExampleModel(), config, make_stream())
        resumed.resume(checkpoint)
        resumed.fit()
        equal = all(torch.equal(tensor, resumed.model.state_dict()[name])
                    for name, tensor in uninterrupted.model.state_dict().items())
        assert equal
        print("Exact resumed model parity:", equal)
        print("Completed optimizer steps:", resumed.global_step)


if __name__ == "__main__":
    main()
