"""Lossless restart state and strict Core reload for the binding experiment."""

from pathlib import Path
import subprocess
import tempfile

from training.m68_evaluation import ref
from training.m691_protocol import checked_ref
from training.m695_checkpoint import save


KIND = 'alice.m699.core-checkpoint.v1'


def restart_state(optimizer, device):
    import torch
    from training.checkpoint import capture_rng
    from training.m43_task import cpu_tree

    rng = capture_rng(torch.device(device))
    name, keys, index, cached, previous = rng['numpy']
    rng['numpy'] = (name, torch.from_numpy(keys.copy()), index, cached, previous)
    return {'optimizer': cpu_tree(optimizer.state_dict()), 'rng': rng}


def save_restart(path, state, checkpoint, step):
    import torch
    from training.checkpoint import atomic_write

    if path.exists():
        raise FileExistsError(path)

    def compress(handle):
        with subprocess.Popen(['zstd', '-q', '-4', '-T2', '-c'], stdin=subprocess.PIPE, stdout=handle) as writer:
            torch.save({'kind': KIND, 'checkpoint': checkpoint, 'step': step, **state}, writer.stdin)
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError('Lossless checkpoint state compression failed')

    atomic_write(path, compress)
    return ref(path)


def load_restart(pointer, checkpoint, step):
    import torch

    path = checked_ref(pointer)
    # An anonymous file gives the torch ZIP reader seekable storage without a
    # second permanent copy. It is released as soon as the tensors are read.
    with tempfile.TemporaryFile(dir=Path('/dev/shm')) as handle:
        subprocess.run(['zstd', '-q', '-d', '-c', '--', str(path)], stdout=handle, check=True)
        handle.seek(0)
        state = torch.load(handle, map_location='cpu', weights_only=True)
    if (state['kind'], state['checkpoint'], state['step']) != (KIND, checkpoint, step):
        raise ValueError('Restart state belongs to another checkpoint or update')
    return state


def restore_restart(state, optimizer, device):
    import torch
    from training.checkpoint import restore_rng

    rng = dict(state['rng'])
    name, keys, index, cached, previous = rng['numpy']
    rng['numpy'] = (name, keys.numpy(), index, cached, previous)
    optimizer.load_state_dict(state['optimizer'])
    restore_rng(rng, torch.device(device))


def save_readout(directory, model, optimizer, metadata):
    path = directory / f'step-{metadata["step"]:04d}.pt'
    checkpoint = save(path, model, {**metadata, 'kind': KIND})
    state = restart_state(optimizer, 'cuda:0')
    restart = save_restart(path.with_suffix('.resume.pt.zst'), state, checkpoint, metadata['step'])
    return checkpoint, restart


def load_locked(path, device='cuda:0'):
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model
    from training.m691_protocol import read
    from training.m698_training import load_locked as load_legacy
    from training.m699_protocol import EXPERIMENTS

    path = Path(path).absolute()
    if not path.is_relative_to(EXPERIMENTS):
        return load_legacy(path, device)
    if path.resolve() != path:
        raise ValueError('Use the sealed local D2 checkpoint path')
    receipt = read(path.with_suffix('.json'))
    if receipt['kind'] != KIND or receipt['arm'] != 'D2' or checked_ref(receipt['checkpoint']) != path:
        raise ValueError('D2 checkpoint receipt differs')
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if payload['metadata'] != {key: value for key, value in receipt.items() if key != 'checkpoint'}:
        raise ValueError('D2 checkpoint payload does not match its receipt')
    model = build_model('A')
    model.load_state_dict(payload['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != receipt['model_tensor_sha256']:
        raise ValueError('Strict D2 reload changed Core tensors')
    return model.to(device), receipt
