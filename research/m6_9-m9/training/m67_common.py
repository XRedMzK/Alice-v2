"""M6.7 continuation contracts; production model and historical artifacts are read-only."""
from pathlib import Path
import hashlib
import json
import math
import os
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/m6_7'
EVIDENCE = ROOT/'docs/evidence/m6_7'
EXPERIMENTS = ROOT/'experiments/m6_7'
SOURCE = ROOT/'experiments/m5_5/A-lr100-s5150/milestones/targets-400000000.pt'
SOURCE_SHA = '605b6c0ff555f6dca414247818132ac79a927a6cc19fbd98ef062bb772a4c473'
PROFILE_SHA = '09d078ffa14591948ffcf23476ab68bfbc7e63dd2f05c236cfec0b41386ca0a6'
HORIZON = 999_999_976
STABLE_END = 799_999_981
FULL = 'm67.resume_full.v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path=Path(path).absolute()
    if path.resolve()!=path or not path.is_relative_to(ROOT):
        raise ValueError('Literal local repository path required')
    return {'path':str(path.relative_to(ROOT)), 'sha256':sha(path), 'bytes':path.stat().st_size}


def checked(reference):
    path=ROOT/reference['path']
    if ref(path)!=reference:raise ValueError('Pinned reference changed: '+str(path))
    return path


def lr_at(targets):
    if type(targets) is not int or not 0<=targets<=HORIZON:
        raise ValueError('Target coordinate outside the single finite WSD')
    if targets<=STABLE_END:return 1e-4
    if targets==HORIZON:return 0.
    return 1e-4*.5*(1+math.cos(math.pi*(targets-STABLE_END)/(HORIZON-STABLE_END)))


def load_source(device='cuda:0'):
    import torch
    from training.checkpoint import restore_rng
    from training.m52_models import build_model
    from training.native_task import adamw_groups
    from training.m51_engine import tensor_hash
    from training.m57_engine import state_digest
    from training.engine import _cpu_state
    if sha(SOURCE)!=SOURCE_SHA:raise ValueError('A400M full-file SHA differs')
    source=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=True)
    if source['checkpoint_kind']!='m55.resume_full.v1' or source['counts']['targets']!=400_000_000 or source['step']!=54681:
        raise ValueError('Verified full stable A400M required')
    model=build_model('A',source['config']['model_config'])
    model.load_state_dict(source['model'],strict=True)
    if sum(p.numel() for p in model.parameters())!=137_942_672 or tensor_hash(model)!=source['model_tensor_sha256']:
        raise ValueError('Production NativeCore identity differs')
    model.set_bridge_reader(None)
    model.to(device)
    groups,partition=adamw_groups(model,.1)
    if partition!=source['optimizer_parameter_groups']:
        raise ValueError('Named Adam parameter partition differs from A400M')
    optimizer=torch.optim.AdamW(groups,lr=1e-4,foreach=False)
    optimizer.load_state_dict(source['optimizer'])
    if state_digest(_cpu_state(optimizer.state_dict()))!=state_digest(source['optimizer']):
        raise ValueError('A400M Adam/RNG handoff must preserve full moments and steps')
    if any(g['lr']!=1e-4 for g in optimizer.param_groups):raise ValueError('Stable source LR differs')
    restore_rng(source['rng'],torch.device(device))
    return model,optimizer,partition,source


def worker_check(monitor):
    if os.environ.get('M67_JOB')!='1':raise RuntimeError('Bounded M67 supervisor required')
    if time.time()>=float(os.environ['M67_DEADLINE_UNIX']):raise TimeoutError('Finite worker deadline')
    snap=monitor.snapshot()
    if snap['memory_limit_exceeded'] or snap['gpu_memory_used_bytes'] is None:
        raise RuntimeError('Physical VRAM measurement/cap failed')
    if snap['telemetry_status']!='nvml' or snap['gpu_power_w'] is None:
        raise RuntimeError('NVML power measurement required')
    if monitor.gpu_info['power_limit_w']!=400:raise RuntimeError('Unchanged 400W power limit required')
    if shutil.disk_usage(ROOT).free<100*1024**3:raise RuntimeError('SSD reserve below100GiB')
    return snap
