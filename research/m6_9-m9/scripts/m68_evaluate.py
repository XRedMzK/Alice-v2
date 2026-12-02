"""Bounded M68 source/candidate readout; model-only load, never train or activate."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_candidate(path, device):
    import torch
    from training.m68_common import SOURCE, SOURCE_SHA, SOURCE_MODEL_SHA, FULL, load_source, ref, sha, read, checked
    from training.m52_models import build_model, model_manifest
    from training.m51_engine import tensor_hash
    path = Path(path).absolute()
    if path.resolve()!=path or path.is_symlink() or not path.is_file() or path.stat().st_uid!=os.getuid():
        raise ValueError('Owned literal regular checkpoint required')
    if path == SOURCE:
        return load_source(device)
    if not path.is_relative_to(ROOT/'experiments/m6_8'):
        raise ValueError('Only pinned M67 source or separate M68 candidate allowed')
    sidecar = path.with_suffix('.json')
    receipt = read(sidecar); identity = ref(path)
    if (Path(receipt['checkpoint']) != path or receipt['sha256'] != identity['sha256']
            or receipt['bytes'] != identity['bytes']):
        raise ValueError('Candidate full SHA/size differs from atomic sidecar')
    saved = torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if saved['checkpoint_kind'] != FULL or not saved['completed_optimizer_step']:
        raise ValueError('Completed full M68 post-training state required')
    origin = saved['origin']
    if (origin['checkpoint']['path'] != str(SOURCE.relative_to(ROOT))
            or origin['checkpoint']['sha256'] != SOURCE_SHA
            or origin['model_tensor_sha256'] != SOURCE_MODEL_SHA
            or origin['source_Adam_step'] != 212741 or origin['source_WSD_next_lr'] != 0
            or origin['inherited_optimizer'] is not False or origin['inherited_scheduler'] is not False):
        raise ValueError('Candidate must derive from completed M67 with a separate optimizer/schedule')
    checked(saved['plan'])
    model = build_model('A', {})
    model.load_state_dict(saved['model'],strict=True); model.set_bridge_reader(None)
    digest = tensor_hash(model); manifest = model_manifest(model,'A')
    if (digest != saved['model_tensor_sha256'] or digest != receipt['model_tensor_sha256']
            or manifest['parameters']['total'] != 137942672
            or any(not bool(torch.isfinite(value).all()) for value in saved['model'].values())):
        raise ValueError('Candidate numerical/model identity differs')
    info = dict(checkpoint=identity,model_tensor_sha256=digest,
                checkpoint_kind=FULL,parameters=137942672,optimizer_loaded=False,
                production_activated=False,source_M67_SHA=SOURCE_SHA,source_model_SHA=SOURCE_MODEL_SHA)
    del saved
    return model.to(device), info


def main():
    from training.m68_common import SOURCE, EVIDENCE, worker_check, ref
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=SOURCE)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',choices=('native','chunk','fused_recurrent'),default='chunk')
    parser.add_argument('--precision',choices=('bf16','fp32'),default='bf16')
    parser.add_argument('--no-language',action='store_true')
    parser.add_argument('--no-behavior',action='store_true')
    parser.add_argument('--historical',action='store_true')
    args = parser.parse_args()
    import torch
    from training.resources import ResourceMonitor
    from training.checkpoint import write_json
    from training.m68_evaluation import evaluate
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    monitor = ResourceMonitor('cuda:0',max_vram_gib=28,min_free_vram_gib=4)
    monitor.preflight();monitor.start()
    try:
        worker_check(monitor)
        torch.cuda.set_per_process_memory_fraction(24*1024**3/monitor.gpu_info['total_memory_bytes'])
        attempt=Path(os.environ['M68_ATTEMPT_DIR'])
        write_json(attempt/'worker_progress.json',dict(physical_supervised_targets=0,completed_optimizer_updates=0))
        model,info=load_candidate(args.checkpoint,'cuda:0');model.eval()
        result=evaluate(model,args.output,check=lambda:worker_check(monitor),backend=args.backend,
            precision=args.precision,include_language=not args.no_language,
            include_behavior=not args.no_behavior,include_historical=args.historical)
        write_json(attempt/'evaluation_result.json',dict(passed=result['passed'],source=info,
            readout=ref(args.output.absolute()/'readout.json'),resources=monitor.snapshot()))
        print(json.dumps(dict(passed=result['passed'],backend=args.backend,
            macro_ce=result.get('macro_ce'),narrative_ce=result.get('narrative_ce'),
            behavior=result.get('behavior',{}).get('all'))),flush=True)
    finally:
        monitor.stop()


if __name__ == '__main__':
    main()
