"""Frozen-Core M4.3 objectives and trusted fresh-bank training helpers.

The runtime Reader receives banks, grants and prefix lengths only. Gold values
belong to confirmed writes and offline CE/KL targets, never to its read path.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import torch
from torch.nn import functional as F

from alice.memory.neural import FastMemory
from alice.memory.reader import BankBinding, NeuralMemoryReader
from training.checkpoint import capture_rng
from training.engine import _state_equal
from training.m4_task import anchors, semantic_vectors, state_hash
from training.text_task import encode_prompt

DEFAULTS = {
    'max_steps':1200, 'learning_rate':.001, 'weight_decay':.01,
    'warmup_steps':100, 'gradient_clip_norm':1., 'kl_temperature':2.,
    'kl_weight':1., 'delta_weight':.001, 'delta_ratio_free':1.,
    'evaluate_every':100, 'patience':3, 'plateau_min_steps':600,
    'success_exact':.90, 'success_shuffle_gap':.50,
    'success_min_steps':400, 'success_consecutive':2, 'seed':4301,
    'max_new_tokens':8,
}


def verify_precontrols(path,abi):
    """Require measured positive A/B/C controls before any Bridge optimizer."""
    from pathlib import Path
    path=Path(path)
    if not path.is_file():raise ValueError('M4.3 measured precontrols are missing; Bridge training forbidden')
    try:value=json.loads(path.read_text())
    except (ValueError,OSError) as error:
        raise ValueError('Invalid M4.3 precontrols recording') from error
    if (not isinstance(value,dict) or value.get('pre_bridge_gates_passed') is not True
            or value.get('core_state_unchanged') is not True):
        raise ValueError('M4.3 precontrols gates/Core preservation failed')
    a,b,c=(value.get(name) for name in ('control_a','control_b','control_c'))
    if any(not isinstance(control,dict) or control.get('passed') is not True for control in (a,b,c)):
        raise ValueError('M4.3 precontrols A/B/C must all pass')
    if (type(a.get('count')) is not int or a['count']<1
            or any(a.get(key)!=a['count'] for key in ('exact_correct','correct_first_four','correct_eos'))):
        raise ValueError('M4.3 visible-fact precontrol A is not fully correct with EOS')
    error=b.get('max_read_l2_error')
    if (type(b.get('count')) is not int or b['count']<1
            or any(b.get(key)!=b['count'] for key in ('correct_value_code','correct_key_top1'))
            or type(error) not in (float,int) or not math.isfinite(error) or not 0<=error<=.05):
        raise ValueError('M4.3 neural-bank precontrol B failed correct reads/error bound')
    expected=abi.manifest() if hasattr(abi,'manifest') else abi
    if (c.get('new_abi')!=expected or any(c.get(key) is not True for key in
            ('core_hash_pinned','tokenizer_pinned','semantic_frozen')) or c.get('old_memory_reused') is not False):
        raise ValueError('M4.3 compatibility precontrol C differs from loaded new ABI')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def options(value=None):
    value={} if value is None else value
    if not isinstance(value,dict) or set(value)-set(DEFAULTS):
        raise ValueError('Unknown M4.3 Bridge training options')
    result={**DEFAULTS,**value}
    for name in ('max_steps','warmup_steps','evaluate_every','patience','plateau_min_steps',
                 'success_min_steps','success_consecutive','seed','max_new_tokens'):
        if type(result[name]) is not int or result[name]<0:
            raise ValueError('M4.3 integer option differs: '+name)
    if not 1<=result['max_steps']<=1200 or not 0<result['warmup_steps']<result['max_steps']:
        raise ValueError('Bridge training must retain a finite <=1200 update budget')
    for name in ('learning_rate','weight_decay','gradient_clip_norm','kl_temperature',
                 'kl_weight','delta_weight','delta_ratio_free','success_exact','success_shuffle_gap'):
        if type(result[name]) not in (float,int) or not math.isfinite(result[name]) or result[name]<0:
            raise ValueError('M4.3 finite option differs: '+name)
    if not result['learning_rate'] or not result['kl_temperature'] or not result['gradient_clip_norm']:
        raise ValueError('Bridge learning rate, KL temperature and clipping must be positive')
    if not result['evaluate_every'] or not result['patience'] or not result['success_consecutive']:
        raise ValueError('Bridge stopping cadence/patience must be positive')
    if not 0<result['success_exact']<=1 or not 0<=result['success_shuffle_gap']<=1:
        raise ValueError('Bridge success threshold must be a proportion')
    return result


def response_batch(tokenizer,rows,device,*,visible=False):
    """Five explicitly aligned predictors; no EOS is conditioned on itself."""
    if not rows:raise ValueError('A Bridge microbatch must be nonempty')
    prefixes=[encode_prompt(tokenizer,r['visible_prompt' if visible else 'prompt']) for r in rows]
    responses=[tokenizer.encode_user_text(r['answer']) for r in rows]
    if any(len(ids)!=4 for ids in responses):
        raise ValueError('M4.3 requires four spaced bit response tokens')
    lengths=[len(p) for p in prefixes]
    maximum=max(n+4 for n in lengths)
    inputs=torch.full((len(rows),maximum),tokenizer.pad_token_id,dtype=torch.long,device=device)
    targets=torch.tensor([r+[tokenizer.eos_token_id] for r in responses],dtype=torch.long,device=device)
    positions=torch.tensor([[n-1+t for t in range(5)] for n in lengths],device=device)
    for index,(prefix,response) in enumerate(zip(prefixes,responses)):
        inputs[index,:len(prefix)+4]=torch.tensor(prefix+response,device=device)
    return {'input_ids':inputs,'targets':targets,'positions':positions,'prefix_lengths':lengths,
            'same_length':len(set(lengths))==1,'visible':visible}


def aligned_forward(core,batch):
    # Accepted structured formats have equal lengths within a microbatch.
    # Project only their five predictor states, not every prefix vocabulary.
    if batch['same_length']:
        output=core(batch['input_ids'],logits_to_keep=5)
    else:
        output=core(batch['input_ids'])
        output=output[torch.arange(len(output),device=output.device)[:,None],batch['positions']]
    if output.shape[:2]!=batch['targets'].shape:
        raise ValueError('Answer logits are not aligned with four bits and EOS')
    return output


def allowed_indices(vocab,device):
    return torch.tensor([2,6,*range(7,vocab)],device=device,dtype=torch.long)


def teacher_check(logits,targets):
    """Correct conditional argmax at all five positions implies greedy success.

    Each predictor is causally conditioned on the same gold prefix; induction
    from offset0 proves the corresponding unconstrained Native greedy sequence.
    The generic runtime validity mask excludes only reserved control tokens.
    """
    ids=allowed_indices(logits.shape[-1],logits.device)
    emitted=ids[logits.detach().float().index_select(-1,ids).argmax(-1)]
    same=emitted.eq(targets)
    return {'correct_sequences':int(same.all(-1).sum()),'count':len(targets),
            'correct_tokens':int(same.sum()),'token_count':targets.numel(),
            'all_correct':bool(same.all())}


def answer_losses(student,teacher,targets,*,temperature=2.,kl_weight=1.):
    if student.shape!=teacher.shape or student.shape[:2]!=targets.shape or targets.shape[1]!=5:
        raise ValueError('Teacher/student require aligned [B,5,V] logits')
    proof=teacher_check(teacher,targets)
    if not proof['all_correct']:
        raise ValueError('Visible-fact teacher failed greedy four-bit+EOS control; Bridge update forbidden')
    ce=F.cross_entropy(student.float().flatten(0,1),targets.flatten())
    valid=allowed_indices(student.shape[-1],student.device)
    s=student.float().index_select(-1,valid)/temperature
    t=teacher.detach().float().index_select(-1,valid)/temperature
    # Mean per predictor, not batchmean's hidden extra factor of five.
    kl=F.kl_div(s.log_softmax(-1),t.softmax(-1),reduction='none').sum(-1).mean()*temperature**2
    return ce+kl_weight*kl,{'ce':ce,'kl':kl,'teacher':proof}


class TrackingReader:
    """Observe/regularize actual deltas from the unchanged production Reader."""
    def __init__(self,reader,prefix_lengths,*,predictor_count=5,ratio_free=1.):
        self.reader=reader;self.lengths=tuple(prefix_lengths);self.predictor_count=predictor_count
        self.ratio_free=ratio_free;self.ratios={};self.metrics={};self.first_delta={}

    def __call__(self,layer,hidden):
        delta=self.reader(layer,hidden)
        if self.predictor_count is None:
            h=hidden[:,-1:];d=delta[:,-1:]
        else:
            indices=torch.tensor([[n-1+t for t in range(self.predictor_count)] for n in self.lengths],device=hidden.device)
            if int(indices.max())>=hidden.shape[1]:raise ValueError('Delta penalty requested noncausal absent predictors')
            batch=torch.arange(len(hidden),device=hidden.device)[:,None]
            h,d=hidden[batch,indices],delta[batch,indices]
        hn=h.float().norm(dim=-1);dn=d.float().norm(dim=-1)
        ratio=dn/hn.detach().clamp_min(1e-12)
        self.ratios[layer]=ratio
        if layer not in self.first_delta:
            first=torch.tensor(self.lengths,device=hidden.device)-1
            self.first_delta[layer]=delta[torch.arange(len(hidden),device=hidden.device),first].detach().float().cpu()
        self.metrics[layer]={'hidden_norm_mean':float(hn.detach().mean()),
            'delta_norm_mean':float(dn.detach().mean()),'delta_over_hidden_mean':float(ratio.detach().mean()),
            'delta_over_hidden_max':float(ratio.detach().max()),'positions':ratio.numel()}
        return delta

    def penalty(self):
        if not self.ratios:raise ValueError('A delta penalty requires executed memory hooks')
        return torch.stack([F.relu(r-self.ratio_free).square().mean() for r in self.ratios.values()]).mean()


def fast_reader(bridge,authority,ticket,bank,abi,lengths,*,track=True,predictor_count=5,ratio_free=1.):
    grant=authority.grant(ticket,ticket.user_scope,'read')
    reader=NeuralMemoryReader(bridge,authority,[BankBinding(scope=ticket.user_scope,readgrant=grant,fast=bank)],
        mode='fast',confidence_threshold=0.,principal_id=ticket.principal_id,abi=abi)
    reader.begin(lengths)
    return TrackingReader(reader,lengths,predictor_count=predictor_count,ratio_free=ratio_free) if track else reader


def variant_bank(bank,mode):
    """Unpublished tensor ablations; confirmed original is neither edited nor saved."""
    if mode not in ('shuffled','mean'):raise ValueError('Unknown diagnostic memory transform')
    before=state_hash(bank)
    out=FastMemory(bank.capacity,bank.dim,bank.temperature,authority=bank.authority,scope=bank.scope,
                   max_update_norm=bank.max_update_norm,value_norm_limit=bank.value_norm_limit).to(bank.keys.device)
    out.load_state_dict(bank.state_dict());out.key_ids=copy.deepcopy(bank.key_ids)
    out.events=copy.deepcopy(bank.events);out.version=bank.version
    indices=bank.active.nonzero().flatten()
    with torch.no_grad():
        values=bank.values[indices]
        changed=values.roll(1,0) if mode=='shuffled' else values.mean(0,keepdim=True).expand_as(values)
        out.values[indices]=changed
    if state_hash(bank)!=before:raise RuntimeError('Ablation mutated confirmed original bank')
    return out


def key_vectors(core,tokenizer,semantic,bank_record):
    hidden=anchors(core,tokenizer,[r['prompt'] for r in bank_record['queries']],batch_size=8)
    device=next(core.parameters()).device
    return semantic_vectors(semantic,hidden.to(device),kind='key').detach()


def score(row,text,ids,stop):
    symbols=''.join(text.split());gold=row['value']
    binary=bool(symbols) and not set(symbols)-{'0','1'}
    exact=' '.join(text.split())==' '.join(gold)
    length=binary and len(symbols)==4
    return {'id':row['id'],'owner':row['owner'],'key':row['key'],'value':gold,
        'text':text,'token_ids':ids,'stop_reason':stop,'exact':exact,
        'correct_first_four_bits':len(symbols)>=4 and symbols[:4]==gold,
        'correct_length':length,'correct_eos':bool(length and stop=='eos'),
        'character_correct':sum(a==b for a,b in zip(symbols,gold)),'character_total':max(4,len(symbols)),
        'counterfactual_pair_id':row['counterfactual_pair_id'],'counterfactual_variant':row['variant']}


def summarize(rows):
    n=len(rows)
    if not n:raise ValueError('No actual outputs to summarize')
    return {'count':n,'exact_correct':sum(r['exact'] for r in rows),'exact':sum(r['exact'] for r in rows)/n,
        'first_four_correct':sum(r['correct_first_four_bits'] for r in rows),
        'correct_eos':sum(r['correct_eos'] for r in rows),'correct_length':sum(r['correct_length'] for r in rows),
        'character_accuracy':sum(r['character_correct'] for r in rows)/sum(r['character_total'] for r in rows)}


def new_stopping():
    return {'best':None,'stale':0,'success_streak':0,'history':[],'stop_reason':None}


def update_stopping(state,step,metrics,ce,opt):
    on=metrics['on']['exact'];gap=on-metrics['shuffled']['exact']
    if state['history'] and step<=state['history'][-1]['step']:
        raise ValueError('Dev decision steps must increase across Resume')
    if not math.isfinite(ce) or any(not 0<=metrics[k]['exact']<=1 for k in ('on','shuffled','mean')):
        raise ValueError('Dev decision requires finite loss and bounded proportions')
    best=state['best'];improved=best is None or on>best['exact'] or (on==best['exact'] and ce<best['ce']-.001)
    if improved:
        state['best']={'step':step,'exact':on,'ce':ce,'shuffled_exact':metrics['shuffled']['exact'],
                       'mean_exact':metrics['mean']['exact'],'on_minus_shuffled':gap}
        state['stale']=0
    elif step>=opt['plateau_min_steps']:state['stale']+=1
    successful=step>=opt['success_min_steps'] and on>=opt['success_exact'] and gap>=opt['success_shuffle_gap']
    state['success_streak']=state['success_streak']+1 if successful else 0
    if state['success_streak']>=opt['success_consecutive']:state['stop_reason']='dev_success'
    elif state['stale']>=opt['patience']:state['stop_reason']='dev_plateau'
    state['history'].append({'step':step,'on_exact':on,'shuffled_exact':metrics['shuffled']['exact'],
        'on_minus_shuffled':gap,'response_ce':ce,'improved':improved,'stale':state['stale'],
        'success_streak':state['success_streak']})
    return improved


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(cpu_tree(v) for v in value)
    return value


def verify_resume(bridge,optimizer,scheduler,saved,device):
    checks={'bridge_state_equal':state_hash(bridge)==saved['model_sha256'],
        'optimizer_state_equal':_state_equal(cpu_tree(optimizer.state_dict()),saved['optimizer']),
        'scheduler_state_equal':_state_equal(scheduler.state_dict(),saved['scheduler']),
        'rng_state_equal':_state_equal(capture_rng(device),saved['rng']),
        'data_cursor_equal':saved['data_cursor']==saved['step']}
    if not all(checks.values()):raise ValueError('M4.3 actual resumed state differs from saved checkpoint')
    return checks


def cumulative_resources(previous,current):
    result=copy.deepcopy(current)
    if not previous:return result
    for key in ('wall_time_s','gpu_power_coverage_s','gpu_power_samples'):
        result[key]=previous[key]+current[key]
    a,b=previous.get('gpu_energy_wh'),current.get('gpu_energy_wh')
    result['gpu_energy_wh']=a+b if a is not None and b is not None else None
    for key in ('gpu_peak_memory_used_bytes','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes'):
        values=[x for x in (previous.get(key),current.get(key)) if x is not None]
        result[key]=max(values) if values else None
    result['gpu_average_power_w']=(result['gpu_energy_wh']*3600/result['gpu_power_coverage_s']
        if result['gpu_energy_wh'] is not None and result['gpu_power_coverage_s'] else None)
    result['memory_limit_exceeded']=previous['memory_limit_exceeded'] or current['memory_limit_exceeded']
    result['telemetry_errors']={**previous.get('telemetry_errors',{}),**current.get('telemetry_errors',{})}
    return result
