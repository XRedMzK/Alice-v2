"""Strict local M6.9.5 checkpoints and portable FP32 AdamW snapshots."""

from pathlib import Path

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read

EXPERIMENTS = ROOT / 'experiments/m6_9_5'
KIND = 'alice.m695.core-checkpoint.v1'


def save(path, model, metadata, optimizer=None):
    import torch
    from training.checkpoint import save_checkpoint
    from training.m43_task import cpu_tree
    from training.m51_engine import tensor_hash

    if path.exists():
        raise FileExistsError(path)
    meta = {'kind': KIND, **metadata, 'model_tensor_sha256': tensor_hash(model)}
    content = {'metadata': meta, 'model': cpu_tree(model.state_dict())}
    if optimizer is not None:
        content.update(optimizer=cpu_tree(optimizer.state_dict()), torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all())
    save_checkpoint(path, content)
    pin = ref(path)
    write_new(path.with_suffix('.json'), {**meta, 'checkpoint': pin})
    return pin


def load_candidate(path, device='cuda:0'):
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        raise ValueError('Use a locally owned M6.9.5 checkpoint')
    meta = read(path.with_suffix('.json'))
    if meta['kind'] != KIND or checked_ref(meta['checkpoint']) != path:
        raise ValueError('Checkpoint identity differs from its metadata')
    content = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if content['metadata'] != {key: value for key, value in meta.items() if key != 'checkpoint'}:
        raise ValueError('Saved metadata differs from the strict receipt')
    model = build_model('A')
    model.load_state_dict(content['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != meta['model_tensor_sha256']:
        raise ValueError('Strict load changed the Core tensor digest')
    return model.to(device), meta
