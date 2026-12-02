"""Bounded autoregressive generation with honest full-prefix recomputation."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time
from typing import Callable

import torch

from .model import AliceNativeCore


@dataclass(frozen=True)
class GenerationResult:
    token_ids: list[int]
    stop_reason: str
    elapsed_s: float


def _ids(value, name: str, vocabulary: int) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of integer token IDs")
    result = tuple(value)
    if any(type(index) is not int or not 0 <= index < vocabulary for index in result):
        raise ValueError(f"{name} contains an invalid token ID")
    return tuple(sorted(set(result)))


@torch.inference_mode()
def generate(model: AliceNativeCore, input_ids: torch.Tensor, max_new_tokens: int, *,
             valid_token_ids: Sequence[int], eos_token_ids: Sequence[int] = (2,),
             stop_token_ids: Sequence[int] = (6,), temperature: float = 0.0,
             top_p: float = 0.9, top_k: int = 0, seed: int = 42,
             cancelled: Callable[[], bool] | None = None, time_limit_s: float = 30.0,
             autocast_bf16: bool = True) -> GenerationResult:
    """Return newly computed IDs, including a terminal EOS/STOP when generated.

    Every step recomputes the entire prefix and local KDA/depth state. Only the
    final-position LM head is projected; no KV/recurrent cache is claimed.
    Tokenizer-valid IDs must be supplied explicitly because the fixture BPE may
    use fewer IDs than the model's reserved output vocabulary. No decoding,
    formatting, predefined answer or donor call occurs in this function.

    Time/cancellation are checked at completed-forward boundaries. A single GPU
    kernel or cold compilation cannot be interrupted inside that boundary.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError("Native generation requires one nonempty prefix [1,T]")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Native generation input_ids must be integer")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(temperature) not in (float, int) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if type(top_p) not in (float, int) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite in (0,1]")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0,2**63)")
    if type(time_limit_s) not in (float, int) or not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("time_limit_s must be finite and positive")
    if type(autocast_bf16) is not bool:
        raise ValueError("autocast_bf16 must be boolean")
    vocabulary = model.config.vocab_size
    valid = _ids(valid_token_ids, "valid_token_ids", vocabulary)
    eos, stop = set(_ids(eos_token_ids, "eos_token_ids", vocabulary)), set(_ids(stop_token_ids, "stop_token_ids", vocabulary))
    if not valid:
        raise ValueError("valid_token_ids cannot be empty")
    if eos & stop:
        raise ValueError("EOS and STOP token sets must be disjoint")
    if bool(((input_ids < 0) | (input_ids >= vocabulary)).any()):
        raise ValueError("Prefix contains an out-of-vocabulary model token")
    if input_ids.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prefix plus generation reserve exceeds the native position window")
    allowed = torch.zeros(vocabulary, device=input_ids.device, dtype=torch.bool)
    allowed[list(valid)] = True
    generator = torch.Generator(device=input_ids.device).manual_seed(seed)
    original_training = model.training
    model.eval()
    current = input_ids
    emitted: list[int] = []
    reason = "max_new_tokens"
    started = time.perf_counter()
    try:
        for _ in range(max_new_tokens):
            if cancelled is not None and cancelled():
                reason = "cancelled"
                break
            if time.perf_counter() - started >= time_limit_s:
                reason = "time_limit"
                break
            with torch.autocast(device_type=current.device.type, dtype=torch.bfloat16,
                                enabled=autocast_bf16 and current.device.type == "cuda"):
                output = model(current, logits_to_keep=1)
            if current.device.type == "cuda":
                torch.cuda.synchronize(current.device)
            if cancelled is not None and cancelled():
                reason = "cancelled"
                break
            if time.perf_counter() - started >= time_limit_s:
                reason = "time_limit"
                break
            if not isinstance(output, torch.Tensor) or output.shape != (1, 1, vocabulary):
                raise ValueError("Native generation requires final-position logits [1,1,V]")
            logits = output[0, -1].float()
            if not bool(torch.isfinite(logits[allowed]).all()):
                raise FloatingPointError("Native Core produced non-finite allowed-token logits")
            logits = logits.masked_fill(~allowed, -torch.inf)
            if temperature == 0:
                token = logits.argmax().reshape(1, 1)
            else:
                # Subtract the maximum in FP64 before scaling. This remains
                # well-defined for arbitrarily small/large finite temperature;
                # negative overflow becomes -inf while at least one score is 0.
                scaled = ((logits.double() - logits[allowed].max().double()) / temperature).float()
                scaled = scaled.masked_fill(~allowed, -torch.inf)
                values, indices = scaled.sort(descending=True)
                if top_k:
                    values = values.masked_fill(torch.arange(vocabulary, device=values.device) >= min(top_k, len(valid)), -torch.inf)
                probabilities = values.softmax(-1)
                previous_mass = probabilities.cumsum(-1) - probabilities
                probabilities = probabilities.masked_fill(previous_mass >= top_p, 0)
                probabilities = probabilities / probabilities.sum()
                selected = torch.multinomial(probabilities, 1, generator=generator)
                token = indices[selected].reshape(1, 1)
            token_id = int(token.item())
            emitted.append(token_id)
            if token_id in eos:
                reason = "eos"
                break
            if token_id in stop:
                reason = "stop"
                break
            current = torch.cat((current, token), dim=1)
            del output, logits
    finally:
        model.train(original_training)
    return GenerationResult(emitted, reason, time.perf_counter() - started)
