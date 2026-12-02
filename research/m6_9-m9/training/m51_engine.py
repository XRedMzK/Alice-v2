"""Finite, token-matched M5.1 runner for distinct Native/Transformer families.

No existing Native/M5.0 numerical source is modified. Shared document rows,
residual target offsets and exact token boundaries are family-independent.
"""
from __future__ import annotations
import copy
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from training.checkpoint import capture_rng,restore_rng,load_checkpoint,save_checkpoint,write_json
from training.engine import _scheduler,_signals,_state_equal,_cpu_state,_recover_online_journal
from training.native_task import adamw_groups,dependency_fingerprint
from training.resources import ResourceMonitor,MemoryBudgetError
from training.m51_transformer import TransformerConfig,SimpleTransformer

ROOT=Path(__file__).resolve().parents[1]
DOMAINS=('ru','en','code')
SOURCE_FILES=('training/m51_engine.py','training/m51_transformer.py','training/m51_corpus.py',
    'training/engine.py','training/checkpoint.py','training/resources.py','training/native_task.py',
    'alice/native/model.py','alice/native/config.py','alice/native/mixers.py','alice/native/tokenizer.py')


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def tensor_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        value=value.detach().cpu().contiguous();h.update(name.encode()+b'\0'+str(value.dtype).encode()+b'\0')
        h.update(json.dumps(list(value.shape)).encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def build_model(family,model_config=None):
    if family=='native':
        from alice.native.config import NativeConfig
        from alice.native.model import AliceNativeCore
        model=AliceNativeCore(NativeConfig.from_dict(model_config or {}));model.set_bridge_reader(None);return model
    if family=='transformer':return SimpleTransformer(TransformerConfig(**(model_config or {})))
    raise ValueError('Explicit family native or transformer required')


def corpus(config,split):
    if config['corpus_kind']=='m50_control':
        from training.m50_corpus import CLMCorpus
        if config['stage']!='control':raise ValueError('Old corpus is positive-control only')
        cls=CLMCorpus
    else:
        from training.m51_corpus import M51Corpus
        cls=M51Corpus
    return cls(config['corpus_manifest'],split=split,sequence_length=config['sequence_length'],seed=config['data_seed'],
        window_limit=config.get('control_windows') if split=='train' else config['validation_windows'])


def validate_config(value):
    c=copy.deepcopy(value)
    required={'schema_version','family','stage','name','output_dir','device','seed','data_seed','model_config','corpus_kind',
        'corpus_manifest','corpus_manifest_sha256','tokenizer_path','tokenizer_sha256','sequence_length','microbatch','accumulation',
        'control_windows','validation_windows','train_panel_windows','target_budget','milestones','pause_tokens','max_steps',
        'learning_rate','weight_decay','warmup_steps','clip_norm','wall_budget_s','source_sha256'}
    if set(c)!=required or c['schema_version']!=1:raise ValueError('Unknown M5.1 configuration schema')
    if c['family'] not in ('native','transformer') or c['stage'] not in ('control','probe','main'):raise ValueError('Invalid family/stage')
    if c['device'] not in ('cpu','cuda:0') or c['seed']!=5150 or c['data_seed']!=5150:raise ValueError('M5.1 requires fresh seed5150')
    if c['corpus_kind'] not in ('m51','m50_control') or c['corpus_kind']=='m50_control' and c['stage']!='control':raise ValueError('Main/probes require new finite corpus')
    for key in ('sequence_length','microbatch','accumulation','validation_windows','train_panel_windows','target_budget','max_steps'):
        if type(c[key]) is not int or c[key]<1:raise ValueError('Invalid positive configuration '+key)
    if c['stage']=='control' and c['max_steps']>16:raise ValueError('Positive control is capped at16 updates')
    if c['stage']=='probe' and c['target_budget']!=262144:raise ValueError('Declared LR probe budget262144 required')
    if c['stage']=='main' and c['target_budget']>100_000_000:raise ValueError('Finite main cap100M targets')
    if not 0<=c['warmup_steps']<c['max_steps'] or c['wall_budget_s']>3600:raise ValueError('Invalid warmup/wall budget')
    for key in ('learning_rate','clip_norm','wall_budget_s'):
        if not math.isfinite(c[key]) or c[key]<=0:raise ValueError('Invalid numeric '+key)
    if c['milestones']!=sorted(set(c['milestones'])) or any(not 0<t<=c['target_budget'] for t in c['milestones']):raise ValueError('Invalid token milestones')
    for path,key in ((c['corpus_manifest'],'corpus_manifest_sha256'),(c['tokenizer_path'],'tokenizer_sha256')):
        if sha(path)!=c[key]:raise ValueError('Frozen data/tokenizer changed')
    for path,digest in c['source_sha256'].items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen numerical/data source changed: '+path)
    if c['device']=='cuda:0' and c['model_config']:
        raise ValueError('CUDA experiments use only accepted default family profiles')
    return c


class TargetStream:
    """Carry untrained labels across exact budget/evaluation/pause boundaries."""
    def __init__(self,data,batch_size):
        self.data=data;self.batch_size=batch_size;self.batch_index=0;self.target_offset=0;self.trained_tokens=0

    def next(self,limit):
        if limit<1:raise ValueError('Positive remaining target limit required')
        raw=self.data.batch(self.batch_index,self.batch_size)
        x=raw['input_ids'];y=raw['targets'].clone();b=raw['target_bytes'].clone();meta=copy.deepcopy(raw['meta'])
        valid=y.reshape(-1).ne(-100).nonzero().flatten();total=len(valid)
        if not total or self.target_offset>=total:raise StopIteration('Finite training stream exhausted')
        count=min(limit,total-self.target_offset);start=self.target_offset
        y.reshape(-1)[valid[:start]]=-100;y.reshape(-1)[valid[start+count:]]=-100;b.masked_fill_(y.eq(-100),0)
        meta.update(raw_batch_index=self.batch_index,target_offset=start,supervised_tokens=count,
            processed_positions=x.numel(),actual_input_tokens=int(x.ne(0).sum()),target_raw_bytes=int(b.sum()),
            eos_targets=int(y.eq(2).sum()),reprocessed_context=start>0)
        self.target_offset+=count;self.trained_tokens+=count
        if self.target_offset==total:self.batch_index+=1;self.target_offset=0
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':meta}

    def state_dict(self):
        return {'kind':'m51.finite-target-cursor.v1','batch_index':self.batch_index,'target_offset':self.target_offset,
            'trained_tokens':self.trained_tokens,'batch_size':self.batch_size,'manifest_sha256':self.data.manifest_sha256}

    def load_state_dict(self,state):
        own=self.state_dict()
        for key in ('kind','batch_size','manifest_sha256'):
            if state[key]!=own[key]:raise ValueError('Finite stream identity differs')
        for key in ('batch_index','target_offset','trained_tokens'):
            if type(state[key]) is not int or state[key]<0:raise ValueError('Invalid target cursor')
            setattr(self,key,state[key])


def packet_hash(packet):
    return {key:hashlib.sha256(packet[key].numpy().tobytes()).hexdigest() for key in ('input_ids','targets','target_bytes')}


def loss(logits,targets):
    if logits.shape[:2]!=targets.shape or not targets.ne(-100).any():raise ValueError('Invalid causal target matrix')
    return F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.reshape(-1),ignore_index=-100)


def evaluate(model,data,config,window_limit=None,check=None):
    count=min(len(data),window_limit or len(data));acc={d:{'nll_sum':0.,'targets':0,'bytes':0,'eos':0,'windows':0} for d in DOMAINS}
    previous=model.training;model.eval()
    try:
        with torch.no_grad():
            for start in range(0,count,config['microbatch']):
                if check:check()
                rows=[data.window(i) for i in range(start,min(start+config['microbatch'],count))]
                x=torch.stack([r['input_ids'] for r in rows]).to(config['device']);y=torch.stack([r['targets'] for r in rows]).to(config['device'])
                with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
                    logits=model(x);nll=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100,reduction='none').reshape(y.shape)
                nll=nll.double().cpu()
                for i,row in enumerate(rows):
                    part=acc[row['meta']['domain']];part['nll_sum']+=float(nll[i].sum());part['targets']+=int(row['targets'].ne(-100).sum())
                    part['bytes']+=int(row['target_bytes'].sum());part['eos']+=int(row['targets'].eq(2).sum());part['windows']+=1
    finally:model.train(previous)
    def measures(v):
        ce=v['nll_sum']/v['targets'] if v['targets'] else None
        return {**v,'ce':ce,'perplexity':math.exp(ce) if ce is not None and ce<700 else None,
            'bpb':v['nll_sum']/math.log(2)/v['bytes'] if v['bytes'] else None}
    total={k:sum(v[k] for v in acc.values()) for k in acc['ru']}
    return {'total':measures(total),'by_domain':{d:measures(v) for d,v in acc.items()},'manifest_sha256':data.manifest_sha256,
        'scope':'All nonpadding document-local next tokens; EOS NLL included,EOS bytes0; fixed document-heldout panel'}


def probe(model,data,device):
    row=data.window(0);ids=row['input_ids'][:min(32,int(row['targets'].ne(-100).sum()))]
    previous=model.training;model.eval()
    try:
        with torch.no_grad(),torch.autocast(torch.device(device).type,dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):
            output=model(ids[None].to(device),logits_to_keep=1).detach().cpu().clone()
    finally:model.train(previous)
    return {'input_ids':ids,'logits':output,'doc_id':row['meta']['doc_id']}


def flop_estimate(model,family,batch,length):
    linear_weights=sum(m.weight.numel() for m in model.modules() if isinstance(m,torch.nn.Linear));c=model.config
    dense=2*batch*length*linear_weights;n_gqa=c.num_hidden_layers if family=='transformer' else c.layer_types.count('gqa')
    square=4*batch*n_gqa*c.num_attention_heads*length*length*c.head_dim
    causal=4*batch*n_gqa*c.num_attention_heads*(length*(length+1)//2)*c.head_dim
    recurrent=0 if family=='transformer' else 7*batch*length*c.layer_types.count('kda')*c.num_attention_heads*c.head_dim*c.head_dim
    return {'forward_dense_GEMM':dense,'forward_attention_logical_causal':causal,'forward_attention_full_square_upper':square,
        'forward_KDA_reference_state_update_approx':recurrent,'training_3x_forward_lower_approx':3*(dense+causal+recurrent),
        'training_3x_forward_square_approx':3*(dense+square+recurrent),
        'scope':'Multiply/add=2 FLOPs; Linear weights used once incltiedLMhead. QK+AV4BHT²D (causal triangular lower). KDA7BTHD² reference recurrence. Backward2xforward assumption.',
        'excluded':'softmax,normalization,RoPE,SwiGLU/gates,short conv,AttnRes and FLA chunk overhead; NOT measured hardware FLOPs or pure-ablation compute equality'}


def train(config,resume=None,stop_after_tokens=None,stop_after_updates=None):
    c=validate_config(config);device=torch.device(c['device']);run=Path(c['output_dir'])/c['name'];run.mkdir(parents=True,exist_ok=True)
    if resume is None and any(run.iterdir()):raise FileExistsError('Never overwrite an existing M5.1 run')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    monitor=ResourceMonitor(device,max_vram_gib=28,min_free_vram_gib=4);step=0;counts={'targets':0,'positions':0,'nonpad_inputs':0,'eos':0,'bytes':0}
    cumulative={'wall':0.,'energy':0.,'coverage':0.,'samples':0,'peak':None};status='completed';history=[];best=None;initial_hash=None
    checkpoint_path=run/'checkpoint.pt';model=None;source=None;source_sha=None
    signals=_signals();signal_state=signals.__enter__()
    def append(file,value):
        with (run/file).open('a') as handle:handle.write(json.dumps(value,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
    def observed():
        v=monitor.snapshot();coverage=cumulative['coverage']+v['gpu_power_coverage_s'];energy=cumulative['energy']+(v['gpu_energy_wh'] or 0.)
        peaks=[p for p in (cumulative['peak'],v['gpu_peak_memory_used_bytes']) if p is not None]
        return {**v,'total_wall_time_s':cumulative['wall']+v['wall_time_s'],'total_gpu_energy_wh':energy if coverage else None,
            'total_gpu_power_coverage_s':coverage,'total_gpu_power_samples':cumulative['samples']+v['gpu_power_samples'],
            'gpu_peak_memory_used_bytes':max(peaks) if peaks else None}
    try:
        monitor.preflight();monitor.start();allocator=None
        if device.type=='cuda':
            if monitor.gpu_info.get('power_limit_w')!=400.:raise RuntimeError('Existing400W required; no power change attempted')
            v=monitor.snapshot();external=max(0,v['gpu_memory_used_bytes']-torch.cuda.memory_reserved(device))
            cap=min(24*2**30,28*2**30-external-2*2**30)
            if cap<=0:raise MemoryBudgetError('No safe allocator room after external+2GiB reserve')
            torch.cuda.set_per_process_memory_fraction(cap/monitor.gpu_info['total_memory_bytes'],device)
            allocator={'cap_bytes':int(cap),'external_bytes':external,'unmanaged_reserve_bytes':2*2**30}
        data=corpus(c,'train');val=corpus(c,'validation');stream=TargetStream(data,c['microbatch'])
        model=build_model(c['family'],c['model_config']).to(device);initial_hash=tensor_hash(model)
        groups,partition=adamw_groups(model,c['weight_decay']);optimizer=torch.optim.AdamW(groups,lr=c['learning_rate'],betas=(.9,.999),foreach=False)
        options={'warmup_steps':c['warmup_steps'],'max_steps':c['max_steps']};scheduler=_scheduler(optimizer,options)
        environment={'torch':torch.__version__,'numpy':np.__version__,'cuda':torch.version.cuda,'gpu':monitor.gpu_info,
            'sources':c['source_sha256'],'precision':'FP32params/BF16autocast','allocator':allocator,'family':c['family'],
            'native_dependencies':dependency_fingerprint(),
            'parameters':model.parameter_counts(),'initial_model_sha256':initial_hash,'initialization':'fresh random seed5150; no warmstart',
            'FLOPs_per_full_microbatch':flop_estimate(model,c['family'],c['microbatch'],c['sequence_length'])}
        fingerprint={k:environment[k] for k in ('torch','numpy','cuda','sources','precision','family','native_dependencies')}
        fingerprint['gpu_identity']={k:(monitor.gpu_info or {}).get(k) for k in ('name','uuid','driver_version')}
        if resume is not None:
            source_sha=sha(resume);source=load_checkpoint(resume)
            if source['config']!=c or source['environment_fingerprint']!=fingerprint:raise ValueError('Frozen resume config/environment differs')
            if source['initial_model_sha256']!=initial_hash:raise ValueError('Fresh origin differs')
            model.load_state_dict(source['model']);optimizer.load_state_dict(source['optimizer']);scheduler.load_state_dict(source['scheduler']);stream.load_state_dict(source['data_state'])
            restore_rng(source['rng'],device);step=source['step'];counts=source['counts'];history=source['history'];best=source['best']
            old=source['resources'];cumulative={'wall':old['total_wall_time_s'],'energy':old['total_gpu_energy_wh'] or 0.,
                'coverage':old['total_gpu_power_coverage_s'],'samples':old['total_gpu_power_samples'],'peak':old['gpu_peak_memory_used_bytes']}
            for journal in ('train_stream.jsonl','metrics.jsonl'):
                path=run/journal
                if path.exists():
                    snapshot=path.read_bytes();_recover_online_journal(path,step)
                    if path.read_bytes()!=snapshot:(run/f'recovery-{time.time_ns()}-{journal}').write_bytes(snapshot)
            checks={'model':_state_equal(_cpu_state(model.state_dict()),source['model']),'Adam':_state_equal(_cpu_state(optimizer.state_dict()),source['optimizer']),
                'scheduler':_state_equal(scheduler.state_dict(),source['scheduler']),'data_cursor':stream.state_dict()==source['data_state'],
                'RNG':_state_equal(capture_rng(device),source['rng']),'fixed_logits':_state_equal(probe(model,data,device),source['probe']),
                'RNG_after_probe':_state_equal(capture_rng(device),source['rng']),'source_unchanged':sha(resume)==source_sha}
            write_json(run/f'resume-{step}.json',{'step':step,'tokens':counts['targets'],'source':str(Path(resume).resolve()),'source_sha256':source_sha,'checks':checks,'all_verified':all(checks.values())})
            if not all(checks.values()):raise ValueError('Actual resumed state differs')
        else:write_json(run/'config.json',c)
        write_json(run/f'environment-{time.time_ns()}.json',environment)
        def budget():
            if monitor.snapshot()['memory_limit_exceeded']:raise MemoryBudgetError('Measured physical GPU use exceeds28GiB')
        def checkpoint(path,final=False):
            saved_probe=probe(model,data,device);states={'model':_cpu_state(model.state_dict()),'optimizer':_cpu_state(optimizer.state_dict())}
            if final:monitor.stop()
            save_checkpoint(path,{'format_version':1,'config':c,'environment_fingerprint':fingerprint,'step':step,**states,'scheduler':scheduler.state_dict(),
                'rng':capture_rng(device),'data_state':stream.state_dict(),'counts':counts,'history':history,'best':best,'resources':observed(),
                'initial_model_sha256':initial_hash,'probe':saved_probe,'optimizer_parameter_groups':partition,
                # Native export compatibility: an offline generic tensor-only export, never Transformer impersonation.
                'completed_supervised_tokens':counts['targets'],'completed_input_tokens':counts['positions'],
                'completed_eos_tokens':counts['eos'],'completed_target_raw_bytes':counts['bytes']})
        def evaluate_point():
            nonlocal best
            dev=evaluate(model,val,c,check=budget);panel=evaluate(model,data,c,c['train_panel_windows'],budget)
            result={'step':step,'targets':counts['targets'],'validation':dev,'train_panel':panel,
                'gap':dev['total']['ce']-panel['total']['ce']}
            improved=best is None or dev['total']['ce']<best['ce']-1e-12
            if improved:best={'step':step,'targets':counts['targets'],'ce':dev['total']['ce'],
                'checkpoint':str(run/'best_checkpoint.pt') if c['stage']=='main' else None}
            history.append({'step':step,'targets':counts['targets'],'dev_ce':dev['total']['ce'],'train_ce':panel['total']['ce'],'improved':improved})
            write_json(run/f'dev-{counts["targets"]}.json',{**result,'improved':improved,'resources':observed()})
            if improved and c['stage']=='main':checkpoint(run/'best_checkpoint.pt')
        if not history:evaluate_point();checkpoint(checkpoint_path)
        start_step=step;pause=stop_after_tokens
        boundaries=sorted(set([*c['milestones'],c['target_budget'],*([c['pause_tokens']] if c['pause_tokens'] else []),*([pause] if pause else [])]))
        with nullcontext(signal_state) as signal:
            while counts['targets']<c['target_budget'] and step<c['max_steps']:
                if pause is not None and counts['targets']>=pause:status='paused';break
                if signal['requested']:status='interrupted';break
                if observed()['total_wall_time_s']>=c['wall_budget_s']:status='time_budget';break
                started=time.perf_counter()
                boundary=min(t for t in boundaries if t>counts['targets']);remaining=boundary-counts['targets'];packets=[]
                for _ in range(c['accumulation']):
                    if remaining<=0:break
                    packet=stream.next(remaining);packets.append(packet);remaining-=packet['meta']['supervised_tokens']
                n=sum(p['meta']['supervised_tokens'] for p in packets);optimizer.zero_grad(set_to_none=True);mean_loss=0.
                for packet in packets:
                    x=packet['input_ids'].to(device);y=packet['targets'].to(device)
                    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):value=loss(model(x),y)
                    scalar=float(value.detach());weight=packet['meta']['supervised_tokens']/n
                    if not math.isfinite(scalar):raise FloatingPointError('Nonfinite loss')
                    mean_loss+=scalar*weight;(value*weight).backward()
                norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),c['clip_norm'],error_if_nonfinite=True))
                clipped_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True))
                lr=optimizer.param_groups[0]['lr'];optimizer.step();scheduler.step()
                if device.type=='cuda':torch.cuda.synchronize(device)
                elapsed=time.perf_counter()-started;step+=1
                delta={'targets':n,'positions':sum(p['meta']['processed_positions'] for p in packets),
                    'nonpad_inputs':sum(p['meta']['actual_input_tokens'] for p in packets),'eos':sum(p['meta']['eos_targets'] for p in packets),
                    'bytes':sum(p['meta']['target_raw_bytes'] for p in packets)}
                for key,value in delta.items():counts[key]+=value
                assert counts['targets']==stream.trained_tokens<=c['target_budget']
                append('train_stream.jsonl',{'step':step,'targets':counts['targets'],'cursor':stream.state_dict(),
                    'microbatches':[{'meta':p['meta'],'hashes':packet_hash(p)} for p in packets]})
                append('metrics.jsonl',{'step':step,'counts':counts,'delta':delta,'loss':mean_loss,'lr_used':lr,'gradient_norm_before_clip':norm,
                    'gradient_norm_after_clip':clipped_norm,'clip_norm':c['clip_norm'],
                    'step_s':elapsed,'targets_per_s':n/elapsed,'positions_per_s':delta['positions']/elapsed,'resources':observed()})
                if counts['targets'] in c['milestones'] or counts['targets']==c['target_budget']:evaluate_point()
                if counts['targets']==c['pause_tokens'] or step%256==0:checkpoint(checkpoint_path)
                if stop_after_updates and step-start_step>=stop_after_updates or pause and counts['targets']==pause:
                    status='paused';break
            if step>=c['max_steps'] and counts['targets']<c['target_budget']:status='step_budget'
        if counts['targets']==c['target_budget']:status='completed'
        if counts['targets']==c['target_budget'] and history[-1]['targets']!=counts['targets']:evaluate_point()
        checkpoint(checkpoint_path,final=True)
        summary={'status':status,'step':step,'counts':counts,'best':best,'history':history,'family':c['family'],'parameters':model.parameter_counts(),
            'initial_model_sha256':initial_hash,'initialization':'fresh seed5150, no candidate/probe weights','data_state':stream.state_dict(),
            'Bridge':'disabled','Memory':'disabled','resources':observed(),'closed_test_opened':False}
        write_json(run/'summary.json',summary);return summary
    except BaseException as exc:
        write_json(run/'failure.json',{'type':type(exc).__name__,'message':str(exc),'step':step,'counts':counts,'resources':observed()});raise
    finally:
        write_json(run/'last_session_resources.json',monitor.stop());signals.__exit__(None,None,None)
