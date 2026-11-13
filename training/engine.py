"""Finite generic CLM training, independent of source acquisition or private data.

Batches contain input_ids and next-token labels of identical [B,T] shape.
Labels equal to -100 are ignored. Each row must be document-local; concatenating
independent documents requires additional attention/recurrent-state isolation
and is deliberately not implemented here. The supplied stream must implement
next_batch(), state_dict() and load_state_dict().
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from .resources import MemoryBudgetError


@dataclass(frozen=True)
class TrainingConfig:
    total_steps: int
    learning_rate: float = 3e-4
    warmup_steps: int = 0
    gradient_accumulation: int = 1
    bf16: bool = False
    clip_norm: float = 1.0
    weight_decay: float = 0.01

    def __post_init__(self):
        if (type(self.total_steps) is not int or self.total_steps < 1
                or type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.total_steps
                or type(self.gradient_accumulation) is not int or self.gradient_accumulation < 1
                or type(self.bf16) is not bool):
            raise ValueError("Invalid finite training schedule")
        if (not all(math.isfinite(v) for v in (self.learning_rate, self.clip_norm, self.weight_decay))
                or self.learning_rate <= 0 or self.clip_norm <= 0 or self.weight_decay < 0):
            raise ValueError("Learning rate/clipping must be positive; weight decay nonnegative")


class DocumentBatchStream:
    """One deterministic pass over caller-provided documents; no replacement.

    Documents are sequences of integer token IDs, including caller-chosen BOS/
    EOS if desired. Every adjacent token pair is supervised exactly once. Short
    tails are padded with ignored targets. Rows never cross document boundaries.
    Resume validates the full caller input identity, windowing and batch size.
    This convenience implementation is in-memory, not a corpus ingestion tool.
    """
    def __init__(self, documents, sequence_length, batch_size, *, pad_id=0):
        if (type(sequence_length) is not int or sequence_length < 1
                or type(batch_size) is not int or batch_size < 1
                or type(pad_id) is not int or pad_id < 0):
            raise ValueError("Window length, batch size and padding ID are invalid")
        self.sequence_length, self.batch_size, self.pad_id = sequence_length, batch_size, pad_id
        self.documents = []
        self.windows = []
        identity = hashlib.sha256()
        for document in documents:
            if isinstance(document, torch.Tensor):
                if document.ndim != 1 or document.dtype != torch.long:
                    raise ValueError("Documents must be one-dimensional int64 token sequences")
                values = document.detach().cpu().clone()
            else:
                values_list = list(document)
                if any(type(token) is not int or token < 0 for token in values_list):
                    raise ValueError("Token IDs must be nonnegative integers")
                values = torch.tensor(values_list, dtype=torch.long)
            if values.numel() < 2 or bool((values < 0).any()):
                raise ValueError("Each document must contain at least two nonnegative tokens")
            identity.update(int(values.numel()).to_bytes(8, "little"))
            identity.update(values.numpy().tobytes())
            index = len(self.documents)
            self.documents.append(values)
            self.windows.extend((index, start) for start in range(0, len(values)-1, sequence_length))
        if not self.windows:
            raise ValueError("At least one document is required")
        self.identity = identity.hexdigest()
        self.cursor = 0

    def next_batch(self):
        if self.cursor == len(self.windows):
            raise StopIteration("Document stream exhausted without replacement")
        rows = self.windows[self.cursor:self.cursor + self.batch_size]
        inputs = torch.full((len(rows), self.sequence_length), self.pad_id, dtype=torch.long)
        labels = torch.full_like(inputs, -100)
        for row, (index, start) in enumerate(rows):
            document = self.documents[index]
            count = min(self.sequence_length, len(document) - start - 1)
            inputs[row, :count] = document[start:start+count]
            labels[row, :count] = document[start+1:start+count+1]
        self.cursor += len(rows)
        return {"input_ids": inputs, "labels": labels}

    def state_dict(self):
        return {"identity": self.identity, "cursor": self.cursor,
                "sequence_length": self.sequence_length, "batch_size": self.batch_size,
                "pad_id": self.pad_id, "windows": len(self.windows)}

    def load_state_dict(self, state):
        expected = self.state_dict()
        if (not isinstance(state, dict) or set(state) != set(expected)
                or any(state[name] != value for name, value in expected.items() if name != "cursor")
                or type(state["cursor"]) is not int or not 0 <= state["cursor"] <= len(self.windows)):
            raise ValueError("Stream identity, shape or cursor differs")
        self.cursor = state["cursor"]


class Trainer:
    """AdamW/BF16/warmup/clipping and full-state resume for a finite schedule.

    The model forward must return [B,T,V] logits (a Tensor or .logits object).
    CUDA is optional. ResourceMonitor is optional and owned by the caller:
    start/stop it around the desired lifecycle, including model allocation.
    Checkpoints are accepted only at completed optimizer-step boundaries.
    """
    def __init__(self, model: nn.Module, config: TrainingConfig, stream, *, device="cpu", monitor=None):
        self.device = torch.device(device)
        self.model, self.config, self.stream, self.monitor = model.to(self.device), config, stream, monitor
        if not isinstance(config, TrainingConfig):
            raise ValueError("Trainer requires TrainingConfig")
        if any(not callable(getattr(stream, method, None))
               for method in ("next_batch", "state_dict", "load_state_dict")):
            raise ValueError("Stream must support batches and explicit state resume")
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("No trainable parameters")
        self.optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
        self.global_step, self.supervised_tokens, self.processed_positions = 0, 0, 0
        self._in_step = False
        self._failed = False
        model_config = getattr(model, "config", None)
        self.model_identity = {"class": type(model).__module__ + "." + type(model).__qualname__,
                               "config": model_config.to_dict() if callable(getattr(model_config, "to_dict", None)) else None}
        # Reject nonportable identities immediately instead of making an unsafe checkpoint.
        json.dumps(self.model_identity, allow_nan=False)

    def _rate(self):
        step = self.global_step + 1
        if step <= self.config.warmup_steps:
            return self.config.learning_rate * step / self.config.warmup_steps
        span = max(1, self.config.total_steps - self.config.warmup_steps - 1)
        progress = (step - self.config.warmup_steps - 1) / span
        return self.config.learning_rate * .5 * (1 + math.cos(math.pi * progress))

    def _batch(self, batch):
        if not isinstance(batch, dict) or set(batch) != {"input_ids", "labels"}:
            raise ValueError("Batch requires input_ids and next-token labels")
        inputs, labels = batch["input_ids"], batch["labels"]
        if (not isinstance(inputs, torch.Tensor) or not isinstance(labels, torch.Tensor)
                or inputs.ndim != 2 or labels.shape != inputs.shape or inputs.numel() == 0
                or inputs.dtype != torch.long or labels.dtype != torch.long
                or bool((inputs < 0).any()) or bool(((labels < 0) & (labels != -100)).any())):
            raise ValueError("Inputs/labels must be integer [B,T]; only -100 labels are ignored")
        return inputs.to(self.device), labels.to(self.device)

    def step(self):
        if self._failed:
            raise RuntimeError("Previous step failed; restore a checkpoint before continuing")
        if self.global_step >= self.config.total_steps:
            raise StopIteration("Finite optimizer-step budget exhausted")
        if self._in_step:
            raise RuntimeError("Trainer step cannot be re-entered")
        if self.monitor is not None:
            self.monitor.preflight()
        started = time.perf_counter()
        self._in_step = True
        cursor = self.stream.state_dict()
        rng = capture_rng(self.device)
        update_started = False
        try:
            batches = [self._batch(self.stream.next_batch()) for _ in range(self.config.gradient_accumulation)]
            targets = sum(int((labels != -100).sum()) for _, labels in batches)
            if targets == 0:
                raise ValueError("Optimizer step requires at least one supervised target")
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            rate, loss_sum = self._rate(), 0.0
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            for inputs, labels in batches:
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.config.bf16):
                    result = self.model(inputs)
                    logits = result if isinstance(result, torch.Tensor) else result.logits
                    if logits.ndim != 3 or logits.shape[:2] != labels.shape:
                        raise ValueError("Model must return logits [B,T,V]")
                    loss = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                           ignore_index=-100, reduction="sum")
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite loss; optimizer update was not applied")
                (loss / targets).backward()
                loss_sum += float(loss.detach())
            gradient_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_norm,
                                                     error_if_nonfinite=True)
            if self.monitor is not None and self.monitor.snapshot()["memory_limit_exceeded"]:
                raise MemoryBudgetError("Observed physical memory limit exceeded before optimizer update")
            update_started = True
            self.optimizer.step()
            self.global_step += 1
            self.supervised_tokens += targets
            positions = sum(inputs.numel() for inputs, _ in batches)
            self.processed_positions += positions
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - started
            return {"step": self.global_step, "loss": loss_sum / targets, "learning_rate": rate,
                    "gradient_norm": float(gradient_norm), "supervised_tokens": targets,
                    "processed_positions": positions, "step_wall_s": elapsed,
                    "supervised_tokens_per_s": targets / max(elapsed, 1e-12),
                    "processed_positions_per_s": positions / max(elapsed, 1e-12)}
        except Exception:
            # A failed optimizer may have modified parameters. Never silently
            # continue from a possibly partial update; require explicit resume.
            self._failed = True
            if not update_started:
                self.stream.load_state_dict(cursor)
                restore_rng(rng, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            self._in_step = False

    def fit(self, steps=None):
        remaining = self.config.total_steps - self.global_step
        if steps is not None and (type(steps) is not int or not 0 <= steps <= remaining):
            raise ValueError("Requested steps exceed the finite schedule")
        return [self.step() for _ in range(remaining if steps is None else steps)]

    def save(self, path):
        if self._in_step or self._failed:
            raise RuntimeError("Checkpoint requires a successfully completed optimizer step")
        save_checkpoint(Path(path), {"format_version": 1, "config": asdict(self.config),
                        "model": self.model.state_dict(), "model_identity": self.model_identity,
                        "optimizer": self.optimizer.state_dict(),
                        "global_step": self.global_step, "supervised_tokens": self.supervised_tokens,
                        "processed_positions": self.processed_positions, "stream": self.stream.state_dict(),
                        "rng": capture_rng(self.device), "device_type": self.device.type})

    def resume(self, path):
        if self._in_step:
            raise RuntimeError("Cannot resume during a step")
        state = load_checkpoint(Path(path))
        if (state.get("config") != asdict(self.config) or state.get("device_type") != self.device.type
                or state.get("model_identity") != self.model_identity):
            raise ValueError("Checkpoint schedule, model identity or device type differs")
        if type(state.get("global_step")) is not int or not 0 <= state["global_step"] <= self.config.total_steps:
            raise ValueError("Checkpoint optimizer cursor is invalid")
        expected, saved = self.model.state_dict(), state["model"]
        if (set(expected) != set(saved) or any(not isinstance(saved[name], torch.Tensor)
                or saved[name].shape != tensor.shape or saved[name].dtype != tensor.dtype
                or (saved[name].is_floating_point() and not bool(torch.isfinite(saved[name]).all()))
                for name, tensor in expected.items())):
            raise ValueError("Checkpoint model tensor schema differs")
        self.stream.load_state_dict(state["stream"])
        self.model.load_state_dict(saved, strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], self.device)
        self.global_step = state["global_step"]
        self.supervised_tokens = state["supervised_tokens"]
        self.processed_positions = state["processed_positions"]
        self._failed = False
