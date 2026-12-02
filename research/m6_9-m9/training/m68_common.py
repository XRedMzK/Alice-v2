"""Versioned M6.8 contracts; historical and production artifacts are read-only."""
from pathlib import Path
import os
import shutil
import time

from training.m67_common import ROOT, sha, read, ref, checked

CONFIG = ROOT/'configs/m6_8'
EVIDENCE = ROOT/'docs/evidence/m6_8'
EXPERIMENTS = ROOT/'experiments/m6_8'
SOURCE = ROOT/'experiments/m6_7/A400-B-WSD-v1/rolling/targets-999999976-8676ea0f09.pt'
SOURCE_SHA = '8ce52da6601581cd682ba2c918592d2d714be2c5739303d754f6a3e9a49e042a'
SOURCE_MODEL_SHA = '85c647d67d3b89b1665cc3bcd93251668ba11d35370ced58399132a6eaa6da0a'
FULL = 'm68.post-training-full.v1'


def load_source(device='cuda:0'):
    import torch
    from training.m52_models import build_model
    from training.m51_engine import tensor_hash
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError('Pinned full M6.7 checkpoint required')
    saved = torch.load(SOURCE, map_location='cpu', weights_only=False, mmap=True)
    if (saved['checkpoint_kind'] != 'm67.resume_full.v1'
            or saved['new_targets'] != 999999976 or saved['new_updates'] != 158060
            or saved['schedule']['next_lr'] != 0):
        raise ValueError('Completed M6.7 source required, never A400 or old WSD')
    model = build_model('A', {})
    model.load_state_dict(saved['model'], strict=True)
    if sum(p.numel() for p in model.parameters()) != 137942672 or tensor_hash(model) != SOURCE_MODEL_SHA:
        raise ValueError('Unchanged production architecture/model digest required')
    model.set_bridge_reader(None)
    info = dict(checkpoint=ref(SOURCE), model_tensor_sha256=SOURCE_MODEL_SHA,
                source_Adam_step=212741, source_WSD_next_lr=0,
                inherited_optimizer=False, inherited_scheduler=False,
                new_post_training_optimizer=True, Bridge=None, Memory=False)
    del saved
    return model.to(device), info


def worker_check(monitor):
    if os.environ.get('M68_JOB') != '1':
        raise RuntimeError('Bounded M68 supervisor required')
    if time.time() >= float(os.environ['M68_DEADLINE_UNIX']):
        raise TimeoutError('Finite M68 worker deadline')
    snap = monitor.snapshot()
    if snap['memory_limit_exceeded'] or snap['gpu_memory_used_bytes'] is None:
        raise RuntimeError('Physical VRAM measurement/cap failed')
    if snap['telemetry_status'] != 'nvml' or snap['gpu_power_w'] is None:
        raise RuntimeError('NVML power measurement required')
    if monitor.gpu_info['power_limit_w'] != 400:
        raise RuntimeError('Unchanged 400W power limit required')
    if shutil.disk_usage(ROOT).free < 100*1024**3:
        raise RuntimeError('SSD reserve below 100GiB')
    return snap
