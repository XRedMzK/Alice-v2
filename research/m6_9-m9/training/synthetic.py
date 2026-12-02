"""Synthetic regression fixture; this is deliberately not an Alice core design."""

from __future__ import annotations

import math

import torch
from torch import nn


class SyntheticRegression(nn.Module):
    """Small stochastic MLP used only to exercise training and RNG restoration."""

    def __init__(self, config: dict):
        super().__init__()
        model = config["model"]
        self.network = nn.Sequential(
            nn.Linear(model["input_dim"], model["hidden_dim"]),
            nn.ReLU(),
            nn.Dropout(model["dropout"]),
            nn.Linear(model["hidden_dim"], model["output_dim"]),
        )

    def forward(self, inputs):
        return self.network(inputs)


def make_datasets(config: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate separate CPU samples with one fixed linear teacher.

    A private generator makes datasets independent of global training RNG states.
    The teacher is generated locally; no pretrained weights or downloads are used.
    """
    model, data = config["model"], config["data"]
    generator = torch.Generator(device="cpu").manual_seed(data["seed"])
    weights = torch.randn(model["input_dim"], model["output_dim"], generator=generator)
    weights /= math.sqrt(model["input_dim"])
    bias = torch.randn(model["output_dim"], generator=generator) * 0.1
    train_x = torch.randn(data["train_samples"], model["input_dim"], generator=generator)
    validation_x = torch.randn(data["validation_samples"], model["input_dim"], generator=generator)
    return train_x, train_x @ weights + bias, validation_x, validation_x @ weights + bias


class StatefulBatchStream:
    """Shuffled batches with explicit epoch, cursor, permutation and RNG state.

    Batches crossing an epoch boundary take the remaining old-epoch samples and
    then samples from the next permutation, so every batch has the requested size.
    There are no workers or implicit prefetch state to restore.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int, seed: int):
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise ValueError("x and y must be tensors")
        if x.ndim == 0 or y.ndim == 0 or len(x) != len(y) or len(x) == 0:
            raise ValueError("x and y must have the same nonzero sample count")
        if x.device.type != "cpu" or y.device.type != "cpu":
            raise ValueError("The resumable synthetic stream expects CPU datasets")
        if type(batch_size) is not int or not 1 <= batch_size <= len(x):
            raise ValueError("batch_size must be an integer between 1 and sample count")
        self.x, self.y = x, y
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.order = torch.randperm(len(x), generator=self.generator)
        self.epoch = 0
        self.position = 0

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        remaining = self.batch_size
        indices = []
        while remaining:
            if self.position == len(self.x):
                self.order = torch.randperm(len(self.x), generator=self.generator)
                self.position = 0
                self.epoch += 1
            count = min(remaining, len(self.x) - self.position)
            indices.append(self.order[self.position : self.position + count])
            self.position += count
            remaining -= count
        index = torch.cat(indices)
        return self.x[index], self.y[index]

    def state_dict(self) -> dict:
        """Return detached copies so later iteration cannot mutate a checkpoint."""
        return {
            "version": 1,
            "sample_count": len(self.x),
            "batch_size": self.batch_size,
            "epoch": self.epoch,
            "position": self.position,
            "order": self.order.clone(),
            "generator_state": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Validate the entire saved stream before applying any of its state."""
        keys = {"version", "sample_count", "batch_size", "epoch", "position", "order", "generator_state"}
        if not isinstance(state, dict) or set(state) != keys:
            raise ValueError("Malformed batch stream state")
        for key in ("version", "sample_count", "batch_size", "epoch", "position"):
            if type(state[key]) is not int:
                raise ValueError(f"Invalid stream {key}")
        if state["version"] != 1 or state["sample_count"] != len(self.x) or state["batch_size"] != self.batch_size:
            raise ValueError("Batch stream version or dataset/batch size mismatch")
        if state["epoch"] < 0 or not 0 <= state["position"] <= len(self.x):
            raise ValueError("Invalid stream epoch or position")
        order = state["order"]
        if not isinstance(order, torch.Tensor) or order.device.type != "cpu" or order.dtype != torch.int64 or order.shape != (len(self.x),):
            raise ValueError("Invalid stream permutation")
        if not torch.equal(order.sort().values, torch.arange(len(self.x))):
            raise ValueError("Stream permutation must contain every sample exactly once")
        restored_generator = torch.Generator(device="cpu")
        try:
            restored_generator.set_state(state["generator_state"])
        except (TypeError, RuntimeError) as error:
            raise ValueError("Invalid stream generator state") from error
        self.generator = restored_generator
        self.order = order.clone()
        self.epoch = state["epoch"]
        self.position = state["position"]
