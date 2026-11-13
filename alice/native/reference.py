# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license reproduced in
# licenses/flash-linear-attention.MIT.txt. For all contributors, visit:
# https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Modified for this distribution: portable PyTorch-only primitives and a
# parameter-only KDA subset; removed optimized kernels, caches and extra modes.
# See NOTICE.md for attribution and the upstream revision.
"""Portable reference primitives adapted from Flash Linear Attention.

These deliberately simple implementations favor inspection and CPU testing.
They do not provide the throughput of the optional optimized CUDA kernels.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def naive_attnres(query, residuals, rms_weight, output_rms_weight=None,
                  rms_eps=1e-6, scale=1.0, return_weights=False):
    """Mix residual sources along depth using RMS-normalized attention keys."""
    if not residuals:
        raise ValueError("Attention residuals need at least one source")
    output_shape = residuals[0].shape
    width = output_shape[-1]
    stacked = torch.stack(tuple(value.reshape(-1, width) for value in residuals), dim=0)
    values = stacked.float()
    keys = F.rms_norm(values, (width,), rms_weight.flatten().float(), rms_eps)
    probabilities = torch.einsum("lnd,d->ln", keys, query.flatten().float() * scale).softmax(dim=0)
    output = torch.einsum("ln,lnd->nd", probabilities, values).reshape(output_shape)
    if output_rms_weight is not None:
        output = F.rms_norm(output, (width,), output_rms_weight.float(), rms_eps)
    output = output.to(stacked.dtype)
    if return_weights:
        return output, probabilities.reshape(len(residuals), *output_shape[:-1])
    return output


def naive_recurrent_kda(q, k, v, g, beta, scale=None, initial_state=None,
                        output_final_state=False):
    """Direct FP32 state recurrence; inputs are [batch,time,head,feature]."""
    dtype = v.dtype
    batch, length, query_heads, key_width = q.shape
    value_heads, value_width = v.shape[2:]
    if value_heads % query_heads:
        raise ValueError("Value heads must be divisible by query heads")
    groups = value_heads // query_heads
    scale = key_width ** -0.5 if scale is None else scale
    q, k, v, g, beta = (value.float() for value in (q, k, v, g, beta))
    q = q.repeat_interleave(groups, dim=2) * scale
    k = k.repeat_interleave(groups, dim=2)
    state = k.new_zeros(batch, value_heads, key_width, value_width)
    if initial_state is not None:
        state = state + initial_state.float()
    output = torch.zeros_like(v)
    for index in range(length):
        query, key, value = q[:, index], k[:, index], v[:, index]
        decay, strength = g[:, index], beta[:, index]
        state = state * decay[..., None].exp()
        residual = value - (key[..., None] * state).sum(-2)
        state = state + torch.einsum("bhk,bhv->bhkv", strength[..., None] * key, residual)
        output[:, index] = torch.einsum("bhk,bhkv->bhv", query, state)
    return output.to(dtype), state if output_final_state else None


class _RMSScale(nn.Module):
    def __init__(self, width, epsilon):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.register_parameter("bias", None)
        self.eps = epsilon
        self.activation = "sigmoid"


class ReferenceKDAParameters(nn.Module):
    """FLA-compatible parameter layout for equal KDA query/value head widths.

    Execution belongs to the caller's reference recurrence. Restricting this
    container to the native model's declared configuration avoids presenting
    unsupported upstream modes as implemented.
    """
    def __init__(self, *, hidden_size, num_heads, head_dim, expand_v=1,
                 mode="chunk", use_short_conv=True, conv_size=4, conv_bias=False,
                 allow_neg_eigval=False, layer_idx=None, norm_eps=1e-6):
        super().__init__()
        if (expand_v != 1 or allow_neg_eigval or conv_bias
                or hidden_size != num_heads * head_dim or mode != "chunk"):
            raise ValueError("Unsupported portable KDA parameter configuration")
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        if use_short_conv:
            for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
                setattr(self, name, nn.Conv1d(hidden_size, hidden_size, conv_size,
                                             padding=conv_size - 1, groups=hidden_size,
                                             bias=False))
        self.f_proj = nn.Sequential(nn.Linear(hidden_size, head_dim, bias=False),
                                    nn.Linear(head_dim, hidden_size, bias=False))
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32).uniform_(1, 16).log())
        self.A_log._no_weight_decay = True
        dt = torch.exp(torch.rand(hidden_size, dtype=torch.float32)
                       * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True
        self.g_proj = nn.Sequential(nn.Linear(hidden_size, head_dim, bias=False),
                                    nn.Linear(head_dim, hidden_size, bias=True))
        self.o_norm = _RMSScale(head_dim, norm_eps)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
