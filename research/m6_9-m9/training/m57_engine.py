"""M57 paired ordinary/mixed finite WSD with exact matched target geometry and Resume.

A-balanced-440M full M56 state is verified before explicitly replacing scheduler and dataset.
No architecture, production artifact, prior source or prior checkpoint is edited.
"""
from __future__ import annotations
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from training.checkpoint import capture_rng,restore_rng,load_checkpoint,save_checkpoint,write_json
from training.engine import _state_equal,_cpu_state,_recover_online_journal
from training.native_task import adamw_groups,dependency_fingerprint
from training.resources import ResourceMonitor,MemoryBudgetError
from training.m51_engine import TargetStream,loss,probe,tensor_hash,packet_hash
from training.m52_models import build_model,model_manifest,source_manifest
from training.m57_schedule import Schedule,validate as validate_schedule,DECAY
from training.m57_checkpoint import DurableStore,sha,read,object_sha,FULL
ROOT=Path(__file__).resolve().parents[1]
CACHE_DIR=str(Path.home() / '.triton' / 'cache')
CURSOR_KIND='m57.paired-target-cursor.v1'
TOKENIZER_SHA='e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'


def hashes():
    from training.m56_engine import hashes as prior_hashes
    names=set(prior_hashes())|{'training/m57_engine.py','training/m57_schedule.py','training/m57_checkpoint.py',
        'training/m57_corpus.py','training/m57_evaluation.py','scripts/train_m57.py','scripts/validate_m57_checkpoint.py','scripts/prepare_m57_config.py'}
    return {name:sha(ROOT/name) for name in sorted(names)}


class Stream(TargetStream):
    def state_dict(self):return {**super().state_dict(),'kind':CURSOR_KIND}



def corpus(c,old=False):
    if old:raise ValueError('No old-order reader is used for an explicit M57 phase')
    from training.m57_corpus import M57Corpus
    return M57Corpus(c['corpus_manifest'],branch=c['data_order'],sequence_length=c['sequence_length'],seed=c['data_seed'])


def validation(model,c,check):
    from training.m57_evaluation import evaluate_training_validation
    return evaluate_training_validation(model,c['panel_manifest'],device=c['device'],batch_size=c['microbatch'],check=check)


def validate_config(value):
    c=copy.deepcopy(value)
    keys={'schema_version','execution_allowed','stage','variant','name','output_dir','device','model_config','data_seed','source_checkpoint','source_checkpoint_sha256',
        'expected_source_targets','expected_source_step','expected_source_validation_ce','old_corpus_manifest','old_corpus_manifest_sha256','corpus_manifest','corpus_manifest_sha256','data_order',
        'panel_manifest','panel_manifest_sha256','tokenizer_path','tokenizer_sha256','sequence_length','microbatch','max_updates','target_budget',
        'future_target_budget','schedule_horizon_updates','milestones','pause_targets','schedule','checkpoint_policy','force_durable_updates','pause_after_updates',
        'data_policy_manifest','data_policy_manifest_sha256','causality_window_index','weight_decay','clip_norm','wall_budget_s','cache_dir','source_sha256','plan_path','plan_sha256'}
    if set(c)!=keys or c['schema_version']!=1 or c['execution_allowed'] is not True:raise ValueError('Unknown/non-executable M57 configuration')
    if c['variant']!='A' or c['stage'] not in ('source-control','control','candidate'):raise ValueError('Only controlled A-balanced440M narrative candidates')
    if c['data_order'] not in ('ordinary','mixed'):raise ValueError('Unknown preregistered data mixture')
    if Path(c['name']).name!=c['name'] or c['name'].startswith('.'):raise ValueError('Plain candidate name required')
    if c['device'] not in ('cpu','cuda:0') or c['data_seed']!=5150 or c['cache_dir']!=CACHE_DIR:raise ValueError('Frozen runtime/data policy differs')
    for k in ('sequence_length','microbatch','target_budget','future_target_budget','schedule_horizon_updates'):
        if type(c[k]) is not int or c[k]<1:raise ValueError('Invalid positive '+k)
    if type(c['max_updates']) is not int or c['max_updates']<(0 if c['stage']=='source-control' else 1):raise ValueError('Invalid bounded update count')
    if c['stage']=='source-control':
        if c['max_updates']!=0 or c['target_budget']!=c['expected_source_targets']:raise ValueError('Source control must have zero optimizer updates')
    elif not c['expected_source_targets']<c['target_budget']<=c['future_target_budget']:raise ValueError('Finite target budget differs')
    if c['max_updates']>c['schedule_horizon_updates']:raise ValueError('Finite update horizon differs')
    c['schedule']=validate_schedule(c['schedule']);h=sum(c['schedule'][k] for k in ('warmup_updates','stable_updates','decay_updates'))
    if h!=c['schedule_horizon_updates']:raise ValueError('Full decay horizon differs')
    if c['weight_decay']!=.1 or c['clip_norm']!=1. or not 0<c['wall_budget_s']<=14400:raise ValueError('Frozen Adam/clipping/wall policy differs')
    if c['milestones']!=sorted(set(c['milestones'])) or not c['milestones'] or c['milestones'][0]!=c['expected_source_targets'] or c['milestones'][-1]!=c['future_target_budget']:raise ValueError('Exact cumulative milestones differ')
    if not set(c['pause_targets']).issubset(c['milestones'][1:]) or any(type(v) is not int or not 0<v<=c['max_updates'] for v in c['force_durable_updates']):raise ValueError('Invalid pause/durable boundary')
    if c['pause_after_updates'] is not None and not 0<c['pause_after_updates']<c['max_updates']:raise ValueError('Invalid control pause')
    if c['stage']=='candidate' and (c['target_budget']!=c['future_target_budget'] or c['max_updates']!=h):raise ValueError('Candidates retain complete identical decay horizon')
    if c['device']=='cuda:0':
        if c['model_config'] or c['sequence_length']!=1024 or c['microbatch']!=8 or c['tokenizer_sha256']!=TOKENIZER_SHA or c['expected_source_targets']!=440_000_000 or c['expected_source_step']!=59567:raise ValueError('Production A-balanced440M/T1024/B8/tokenizer required')
        warm=max(1,int(h*.1));stable=int(h*.4)
        expected_schedule={'kind':DECAY,'peak_lr':.0001,'warmup_updates':warm,'stable_updates':stable,'decay_updates':h-warm-stable,'min_lr_ratio':0.}
        if c['future_target_budget']!=460_000_000 or h<8 or c['schedule']!=expected_schedule:raise ValueError('Frozen finite20M matched WSD differs')
        if c['milestones']!=[440_000_000,445_000_000,450_000_000,455_000_000,460_000_000] or c['expected_source_validation_ce']!=2.3699731204670216:raise ValueError('Frozen source/evaluation milestones differ')
        if c['stage']=='control' and c['max_updates']!=8:raise ValueError('Short Resume control is exactly eight updates')
        p=c['checkpoint_policy']
        if not 600<=p['time_interval_s']<=900 or p['step_interval']!=4096 or p['token_interval']!=32_000_000 or p['keep']!=2:raise ValueError('Checkpoint safeguards changed')
        if p['publication_reserve_bytes']<4*2**30 or p['min_free_bytes']<100*2**30:raise ValueError('Durable disk reserve changed')
        if not Path(c['output_dir']).resolve().is_relative_to(ROOT/'experiments/m5_7'):raise ValueError('Only M57 new output namespace allowed')
        if any(not Path(root).resolve().is_relative_to(ROOT) or not any(v in str(Path(root).resolve().relative_to(ROOT)) for v in ('m5_7','m57')) for root in p['stage_roots']):raise ValueError('Protected old stage cannot enter storage policy')
        if c['panel_manifest'] is None:raise ValueError('Frozen open validation panels required')
    for path,key in ((c['source_checkpoint'],'source_checkpoint_sha256'),(c['old_corpus_manifest'],'old_corpus_manifest_sha256'),(c['corpus_manifest'],'corpus_manifest_sha256'),(c['tokenizer_path'],'tokenizer_sha256'),(c['plan_path'],'plan_sha256'),(c['data_policy_manifest'],'data_policy_manifest_sha256')):
        if sha(path)!=c[key]:raise ValueError('Pinned source/data/plan changed')
    if c['panel_manifest'] is not None and sha(c['panel_manifest'])!=c['panel_manifest_sha256']:raise ValueError('Validation panels changed')
    policy=read(c['data_policy_manifest'])
    admitted=policy.get('admitted_categories')
    if (policy.get('kind')!='alice.m57.data-admission.v1' or not isinstance(admitted,list) or 'verified' not in admitted
            or not set(admitted)<= {'verified','synthetic_verified'} or policy.get('research_only_fraction')!=0
            or policy.get('source_weights_imported') is not False or policy.get('synthetic_marked_separately') is not True):
        raise ValueError('Explicit verified/synthetic_verified qualified-only admission required')
    plan=read(c['plan_path'])
    if c['device']=='cuda:0':
        for key,actual in [('source_checkpoint_sha256',c['source_checkpoint_sha256']),('corpus_manifest_sha256',c['corpus_manifest_sha256']),('panel_manifest_sha256',c['panel_manifest_sha256'])]:
            if plan.get(key)!=actual:raise ValueError('Frozen source/data/evaluation plan binding differs: '+key)
        if plan.get('full_wsd_updates')!=h or plan.get('schedule')!=c['schedule']:raise ValueError('Frozen common WSD horizon/options differ')
    for name,digest in c['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Numerical source changed: '+name)
    return c


def full_geometry(data,source_cursor,target_budget,milestones):
    """Count actual updates with each required label boundary, including partial B8."""
    index=source_cursor['batch_index'];offset=source_cursor['target_offset'];targets=source_cursor['trained_tokens'];updates=0;points=[]
    for endpoint in sorted(set(milestones)|{target_budget}):
        if endpoint>target_budget or endpoint<=targets:continue
        while targets<endpoint:
            total=data.target_count_in_batch(index,source_cursor['batch_size']);n=min(total-offset,endpoint-targets)
            if n<1:raise ValueError('Invalid finite cursor geometry')
            targets+=n;offset+=n;updates+=1
            if offset==total:index+=1;offset=0
        points.append({'targets':targets,'completed_updates':updates,'batch_index':index,'target_offset':offset})
    if targets!=target_budget:raise ValueError('Geometry did not cover exact endpoint')
    return {'updates':updates,'milestones':points,'cursor':{'batch_index':index,'target_offset':offset,'trained_tokens':targets,'batch_size':source_cursor['batch_size']}}


def compact_validation(value):
    return {'primary_ce':value['primary_ce'],'panels':{name:entry.get('total',entry) for name,entry in value.get('panels',{}).items()},'closed_test_opened':False}


def validate_evaluation_refs(c,refs):
    if not isinstance(refs,list) or len(refs)>len(c['milestones'])+3:raise ValueError('Bounded evaluation references required')
    for ref in refs:
        path=Path(ref['path']).resolve();run=(Path(c['output_dir'])/c['name']).resolve()
        if not path.is_relative_to(run/'evaluations') or not path.is_file() or sha(path)!=ref['sha256']:raise ValueError('External evaluation reference changed')
        point=read(path)
        if point['step']!=ref['step'] or point['phase_step']!=ref['phase_step'] or point['counts']!=ref['counts'] or compact_validation(point['validation'])!=ref['validation']:raise ValueError('External evaluation metadata binding differs')
        if not math.isfinite(ref['validation']['primary_ce']):raise ValueError('Nonfinite referenced validation')
    return True


def migrate(source,old,data,batch):
    state=source['data_state']
    checks={'old_cursor_kind':state['kind']=='m56.cohort-target-cursor.v1',
        'source_manifest':state['manifest_sha256']==source['config']['corpus_manifest_sha256'],
        'target_counter':state['trained_tokens']==source['counts']['targets'],'batch_size':state['batch_size']==batch,
        'new_cohort_start':data.order in ('ordinary','mixed')}
    if not all(checks.values()):raise ValueError('Source cursor or explicit cohort migration differs')
    stream=Stream(data,batch);stream.trained_tokens=source['counts']['targets']
    return stream,{'kind':'alice.m57.explicit-cohort-migration.v1','checks':checks,'old_cursor':state,'mapped_cursor':stream.state_dict(),
        'new_cohort_targets':data.info.get('total_actual_targets'),'shared_multiset_manifest_sha256':data.manifest_sha256,
        'order':data.order,'order_sha256':data.order_sha256,'not_exact_old_order_resume':True,
        'counts_semantics':'Cumulative supervised presentations; original-exposure metadata separates source-fresh from replayed positions.'}


def saved_probe(model,saved,device):
    ids=saved['input_ids'];was=model.training;model.eval()
    try:
        with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits=model(ids[None].to(device),logits_to_keep=1).detach().cpu().clone()
    finally:model.train(was)
    return {'input_ids':ids,'logits':logits,'doc_id':saved['doc_id']}


def state_digest(value):
    digest=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            t=v.detach().cpu().contiguous();digest.update(str((str(t.dtype),tuple(t.shape))).encode());digest.update(t.numpy().tobytes())
        elif type(v).__module__.startswith('numpy') and hasattr(v,'tobytes'):
            digest.update(str((str(v.dtype),tuple(v.shape))).encode());digest.update(v.tobytes())
        elif isinstance(v,dict):
            digest.update(b'{')
            for key in sorted(v,key=lambda x:(type(x).__name__,repr(x))):visit(key);visit(v[key])
            digest.update(b'}')
        elif isinstance(v,(list,tuple)):
            digest.update(type(v).__name__.encode());digest.update(str(len(v)).encode())
            for item in v:visit(item)
        else:digest.update((type(v).__name__+':'+repr(v)+';').encode())
    visit(value);return digest.hexdigest()


def empty_balance():
    return {'domain_targets':{d:0 for d in ('ru','en','code')},'interval_targets':{d:0 for d in ('ru','en','code')},
        'source_fresh_targets':0,'previously_exposed_targets':0,'ancestry_unknown_targets':0,'completed_intervals':[],
        'component_targets':{k:0 for k in ('shared','replacement','narrative','ordinary')},
        'interval_component_targets':{k:0 for k in ('shared','replacement','narrative','ordinary')},
        'category_targets':{'verified':0,'synthetic_verified':0},'text_kind_targets':{}}


def selected_metadata(packet):
    meta=packet['meta'];begin=meta['target_offset'];end=begin+meta['supervised_tokens'];cursor=0;domains={d:0 for d in ('ru','en','code')};fresh=replayed=unknown=0
    for row in meta['rows']:
        n=row['target_count'];selected=max(0,min(end,cursor+n)-max(begin,cursor));cursor+=n
        if not selected:continue
        domain=row['domain']
        if domain not in domains:raise ValueError('Unknown supervised domain')
        domains[domain]+=selected
        exposure=row['original_exposure_at_A440'];exact=row.get('original_exposure_at_A440_exact',exposure is not None)
        if exposure is None:
            if exact is not False:raise ValueError('Unknown ancestral exposure must be explicitly inexact')
            unknown+=selected
        else:
            if type(exposure) is not int or exposure<0 or exact is not True:raise ValueError('Invalid exact original exposure count')
            if exposure:replayed+=selected
            else:fresh+=selected
    if sum(domains.values())!=meta['supervised_tokens']:raise ValueError('Selected domain metadata differs from actual mask')
    return domains,fresh,replayed,unknown


def selected_components(packet):
    meta=packet['meta'];begin=meta['target_offset'];end=begin+meta['supervised_tokens'];cursor=0
    components={k:0 for k in ('shared','replacement','narrative','ordinary')};categories={'verified':0,'synthetic_verified':0};kinds={}
    for row in meta['rows']:
        n=row['target_count'];selected=max(0,min(end,cursor+n)-max(begin,cursor));cursor+=n
        if not selected:continue
        replacement=row.get('replacement_slot',False);narrative=row.get('is_narrative',False);category=row.get('category','verified');kind=row.get('text_kind','ordinary')
        if type(replacement) is not bool or type(narrative) is not bool or narrative and not replacement:raise ValueError('Invalid actual replacement/narrative slot flags')
        if category not in categories or kind not in ('ordinary','narrative','story','explanation','qa','dialogue'):raise ValueError('Unknown actual data category/text kind')
        components['replacement' if replacement else 'shared']+=selected
        components['narrative' if narrative else 'ordinary']+=selected
        categories[category]+=selected;kinds[kind]=kinds.get(kind,0)+selected
    expected=meta['supervised_tokens']
    if components['shared']+components['replacement']!=expected or components['ordinary']+components['narrative']!=expected or sum(categories.values())!=expected:raise ValueError('Actual component mask accounting differs')
    return components,categories,kinds


def advance_balance(balance,packet,new_total,order,interval_size):
    out=copy.deepcopy(balance);domains,fresh,replayed,unknown=selected_metadata(packet)
    components,categories,kinds=selected_components(packet)
    for key,n in components.items():out['component_targets'][key]+=n;out['interval_component_targets'][key]+=n
    for key,n in categories.items():out['category_targets'][key]+=n
    for key,n in kinds.items():out['text_kind_targets'][key]=out['text_kind_targets'].get(key,0)+n
    for d,n in domains.items():out['domain_targets'][d]+=n;out['interval_targets'][d]+=n
    out['source_fresh_targets']+=fresh;out['previously_exposed_targets']+=replayed;out['ancestry_unknown_targets']+=unknown
    if new_total and new_total%interval_size==0:
        n=sum(out['interval_targets'].values());proportions={d:out['interval_targets'][d]/n for d in domains};targets={'ru':.33,'en':.33,'code':.34}
        passed=all(abs(proportions[d]-targets[d])<=.02+1e-12 for d in domains)
        # Mixture composition is frozen by the paired corpus, not the M56 33/33/34 quota.
        out['completed_intervals'].append({'new_targets_end':new_total,'targets':n,'domain_targets':copy.deepcopy(out['interval_targets']),
            'domain_fractions':proportions,'balanced_quota_passed':passed,'enforced':False,'component_targets':copy.deepcopy(out['interval_component_targets'])})
        out['interval_targets']={d:0 for d in domains};out['interval_component_targets']={k:0 for k in components}
    if sum(out['domain_targets'].values())!=new_total or fresh+replayed+unknown!=packet['meta']['supervised_tokens']:raise ValueError('Runtime exposure/domain totals disagree')
    return out


def validate_control_gate(c):
    path=Path(c['plan_path']).parent/'positive_controls.json';gate=read(path)
    expected={'source_checkpoint_sha256':c['source_checkpoint_sha256'],'corpus_manifest_sha256':c['corpus_manifest_sha256'],'plan_sha256':c['plan_sha256']}
    if gate.get('passed') is not True or any(gate.get(k)!=v for k,v in expected.items()):raise ValueError('Positive-control gate does not bind current inputs')
    proofs={}
    for key in ('source_control','resume_comparison','source_validation','label_eos_control'):
        ref=gate[key];p=Path(ref['path']).resolve()
        if not p.is_relative_to(ROOT/'docs/evidence/m5_7') and c['device']=='cuda:0':raise ValueError('Positive proof outside current evidence namespace')
        if sha(p)!=ref['sha256']:raise ValueError('Positive-control proof SHA differs')
        proofs[key]=read(p)
    source=proofs['source_control'];resume=proofs['resume_comparison'];validation=proofs['source_validation']
    label_control=proofs['label_eos_control']
    if (label_control.get('passed') is not True or label_control.get('corpus_manifest_sha256')!=c['corpus_manifest_sha256']
            or any(label_control.get(key) is not True for key in ('next_token_labels_correct','eos_correct','evaluation_disjoint'))):raise ValueError('Next-token labels/EOS/independence positive control missing or belongs to another corpus')
    if source.get('passed') is not True or source.get('optimizer_updates')!=0 or source.get('source_checkpoint_sha256')!=c['source_checkpoint_sha256']:raise ValueError('Zero-update source control missing')
    if resume.get('passed') is not True or not all(resume.get('checks',{}).values()) or not resume.get('checks'):raise ValueError('Full Resume comparison missing')
    if validation.get('status')!='complete' or validation.get('closed_test_opened') is not False or abs(validation['evaluation']['primary_ce']-c['expected_source_validation_ce'])>1e-6:raise ValueError('Baseline validation positive control missing')
    if validation.get('model',{}).get('checkpoint_sha256')!=c['source_checkpoint_sha256'] or validation['model'].get('targets')!=c['expected_source_targets']:raise ValueError('Baseline validation used a different source')
    return {'path':str(path),'sha256':sha(path),'proofs':gate}


def validate_source_numerics(state):
    c=state['config']
    with torch.device('meta'):model=build_model('A',c['model_config'])
    manifest=model_manifest(model,'A')
    if manifest['architecture_sha256']!=state['model_manifest']['architecture_sha256'] or manifest['tensors']!=state['model_manifest']['tensors']:raise ValueError('Architecture/tensor manifest differs')
    if not torch.equal(state['model']['embed_tokens.weight'],state['model']['lm_head.weight']):raise ValueError('Tied aliases differ')
    model.load_state_dict(state['model'],strict=True,assign=True);model.lm_head.weight=model.embed_tokens.weight
    if any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in model.parameters()) or tensor_hash(model)!=state['model_tensor_sha256']:raise ValueError('Invalid FP32 model/digest')
    _,partition=adamw_groups(model,c.get('weight_decay',.1));optimizer=state['optimizer'];named=dict(model.named_parameters());mapping={}
    if partition!=state['optimizer_parameter_groups'] or len(optimizer['param_groups'])!=len(partition):raise ValueError('Adam name partition differs')
    for group,description in zip(optimizer['param_groups'],partition):
        if len(group['params'])!=len(description['parameter_names']) or group['weight_decay']!=description['weight_decay'] or tuple(group['betas'])!=(.9,.999) or group['eps']!=1e-8 or group['foreach'] is not False:raise ValueError('Adam protocol differs')
        mapping.update(zip(group['params'],description['parameter_names']))
    if set(mapping)!=set(optimizer['state']):raise ValueError('Incomplete Adam state')
    for index,value in optimizer['state'].items():
        if set(value)!={'step','exp_avg','exp_avg_sq'} or float(value['step'])!=state['step']:raise ValueError('Adam global step differs')
        for key in ('exp_avg','exp_avg_sq'):
            t=value[key]
            if t.shape!=named[mapping[index]].shape or t.dtype!=torch.float32 or not torch.isfinite(t).all():raise ValueError('Invalid FP32 Adam moments')
        if (value['exp_avg_sq']<0).any():raise ValueError('Negative Adam second moment')
    return {'native_architecture':True,'FP32_model_digest':True,'complete_FP32_Adam':True}


def validate_full_state(state):
    if state.get('format_version')!=1 or state.get('checkpoint_kind')!=FULL or not state.get('completed_optimizer_step'):raise ValueError('Complete full M57 state required')
    validate_source_numerics(state);c=state['config']
    if not 0<=state['phase_step']<=c['max_updates'] or not c['expected_source_targets']<=state['counts']['targets']<=c['target_budget']:raise ValueError('State exceeds finite update/target horizon')
    options=validate_schedule(c['schedule']);saved=state['scheduler']
    if {k:saved[k] for k in options}!=options or saved['completed_updates']!=state['phase_step']:raise ValueError('Schedule phase/config differs')
    if state['step']!=state['phase_origin_step']+state['phase_step'] or state['data_state']['trained_tokens']!=state['counts']['targets'] or state['data_state']['manifest_sha256']!=c['corpus_manifest_sha256']:raise ValueError('Global/phase/cursor counter differs')
    if state['data_state']['kind']!=CURSOR_KIND:raise ValueError('Cursor kind differs')
    validate_evaluation_refs(c,state['evaluation_refs'])
    balance=state['balance_state'];new=state['counts']['targets']-state['phase_origin_counts']['targets']
    if sum(balance['domain_targets'].values())!=new or balance['source_fresh_targets']+balance['previously_exposed_targets']+balance['ancestry_unknown_targets']!=new:raise ValueError('Checkpoint exposure/domain counters differ')
    components=balance['component_targets']
    if components['shared']+components['replacement']!=new or components['ordinary']+components['narrative']!=new or sum(balance['category_targets'].values())!=new or sum(balance['text_kind_targets'].values())!=new:raise ValueError('Checkpoint actual mixture counters differ')
    if set(state['rng'])!={'python','numpy','torch_cpu','torch_cuda'} or not isinstance(state['rng']['python'],tuple) or not isinstance(state['rng']['numpy'],tuple):raise ValueError('Complete Python/NumPy/Torch RNG state required')
    if state['source_sha256']!=c['source_sha256'] or not torch.isfinite(state['probe']['logits']).all() or state['rng']['torch_cpu'].dtype!=torch.uint8 or not state['rng']['torch_cpu'].numel():raise ValueError('Source/probe/RNG metadata differs')
    rng=state['rng']['torch_cuda']
    if c['device']=='cuda:0' and (not isinstance(rng,list) or len(rng)!=1 or rng[0].dtype!=torch.uint8):raise ValueError('One-GPU CUDA RNG required')
    if c['device']=='cpu' and rng is not None:raise ValueError('CPU checkpoint must have no CUDA RNG')
    return {'valid':True,'checks':{'architecture':True,'model_digest':True,'FP32_Adam':True,'partition':True,'schedule':True,'cursor':True,'completed_step':True,'saved_logits_RNG':True},
        'step':state['step'],'counts':state['counts'],'cursor_sha256':object_sha(state['data_state']),'model_tensor_sha256':state['model_tensor_sha256']}


def process_start_ticks():return int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])


def causality_control(model,data,index,device):
    row=data.window(index);n=min(128,int(row['targets'].ne(-100).sum()));need_ids=row['input_ids'][:n].clone()
    if n<4:raise ValueError('Causality material too short')
    before=capture_rng(device);digest=tensor_hash(model);was=model.training;model.eval();cut=n//2
    local=torch.Generator(device='cpu').manual_seed(5450);changed=need_ids.clone();changed[cut:]=torch.randint(7,model.config.vocab_size,(n-cut,),generator=local)
    try:
        with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            original=model(need_ids[None].to(device));perturbed=model(changed[None].to(device))
        delta=float((original[:,:cut].float()-perturbed[:,:cut].float()).abs().max());finite=bool(torch.isfinite(original).all() and torch.isfinite(perturbed).all())
    finally:model.train(was)
    result={'doc_id':row['meta']['doc_id'],'window_index':index,'length':n,'future_suffix_start':cut,'prefix_max_abs_difference':delta,'tolerance':1e-5,
        'original_input_sha256':hashlib.sha256(need_ids.numpy().tobytes()).hexdigest(),'perturbed_input_sha256':hashlib.sha256(changed.numpy().tobytes()).hexdigest(),
        'finite':finite,'RNG_unchanged':_state_equal(before,capture_rng(device)),'weights_unchanged':tensor_hash(model)==digest,'optimizer_updates':0}
    result['passed']=finite and delta<=1e-5 and result['RNG_unchanged'] and result['weights_unchanged']
    if not result['passed']:raise ValueError('New-data causality control failed')
    return result


def document_isolation_control(model,data,index,device):
    first=data.window(index);second=None
    for offset in range(1,min(len(data)-index,4096)):
        candidate=data.window(index+offset)
        if candidate['meta']['doc_id']!=first['meta']['doc_id']:
            second=candidate;break
    if second is None:raise ValueError('Two independent documents required for batch-isolation control')
    n=min(128,len(first['input_ids']),len(second['input_ids']));ids=torch.stack((first['input_ids'][:n],second['input_ids'][:n])).clone()
    changed=ids.clone();local=torch.Generator(device='cpu').manual_seed(5550);changed[1]=torch.randint(7,model.config.vocab_size,(n,),generator=local)
    before=capture_rng(device);digest=tensor_hash(model);was=model.training;model.eval()
    try:
        with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            original=model(ids.to(device));perturbed=model(changed.to(device))
        delta=float((original[0].float()-perturbed[0].float()).abs().max());finite=bool(torch.isfinite(original).all() and torch.isfinite(perturbed).all())
    finally:model.train(was)
    result={'document_ids':[first['meta']['doc_id'],second['meta']['doc_id']],'batch_size':2,'length':n,'changed_row':1,'observed_row':0,
        'observed_logits_max_abs_difference':delta,'tolerance':1e-5,'finite':finite,'RNG_unchanged':_state_equal(before,capture_rng(device)),
        'weights_unchanged':tensor_hash(model)==digest,'optimizer_updates':0}
    result['passed']=finite and delta<=1e-5 and result['RNG_unchanged'] and result['weights_unchanged']
    if not result['passed']:raise ValueError('Independent-document batch isolation failed')
    return result


@contextmanager
def stop_signals():
    state={'stop':False,'signal':None};old={}
    def request(signum,_frame):state.update(stop=True,signal=signum)
    try:
        for number in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):old[number]=signal.signal(number,request)
        yield state
    finally:
        for number,handler in old.items():signal.signal(number,handler)


def train(config,*,resume=None,stop_after_updates=None):
    entry_started=time.monotonic();c=validate_config(config);config_validation_wall=time.monotonic()-entry_started
    gate=validate_control_gate(c) if c['stage']=='candidate' and c['device']=='cuda:0' else None
    device=torch.device(c['device']);run=Path(c['output_dir'])/c['name'];run.mkdir(parents=True,exist_ok=True)
    if resume is None and any(run.iterdir()):raise FileExistsError('Never overwrite readiness candidate')
    if device.type=='cuda' and os.environ.get('TRITON_CACHE_DIR')!=CACHE_DIR:raise ValueError('Canonical cache must be set before import')
    if device.type=='cuda' and not os.environ.get('M57_SUPERVISOR_JOB'):raise ValueError('Canonical supervisor admission required')
    plan=read(c['plan_path']);max_updates=plan.get('global_new_optimizer_updates_cap',16000);max_targets=plan.get('global_supervised_exposures_cap',60000000)
    if c['stage']=='source-control':update_allowance=target_allowance=0
    else:
        if device.type=='cuda' and any(not os.environ.get(k) for k in ('M57_MAX_PROCESS_UPDATES','M57_MAX_PROCESS_TARGETS')):raise ValueError('Supervisor physical-budget admission required')
        update_allowance=int(os.environ.get('M57_MAX_PROCESS_UPDATES',str(max_updates)));target_allowance=int(os.environ.get('M57_MAX_PROCESS_TARGETS',str(max_targets)))
        if not 0<update_allowance<=max_updates or not 0<target_allowance<=max_targets:raise ValueError('Physical-process admission differs')
    pid=os.getpid();ticks=process_start_ticks();physical={'completed_optimizer_updates_this_process':0,'supervised_targets_this_process':0,'processed_positions_this_process':0}
    def progress(step):write_json(run/'process_progress.json',{'kind':'alice.m57.process-progress.v1','pid':pid,'process_start_ticks':ticks,**physical,'last_completed_step':step})
    def append(name,value):
        with (run/name).open('a') as h:h.write(json.dumps(value,allow_nan=False)+'\n');h.flush();os.fsync(h.fileno())
    physical_name=f'physical_updates-{pid}-{ticks}.jsonl'
    with (run/physical_name).open('x') as h:h.flush();os.fsync(h.fileno())
    progress(c['expected_source_step']);torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    monitor=ResourceMonitor(device,max_vram_gib=28,min_free_vram_gib=4);counts={};step=phase=0;model=None;status='completed';history=[];cuda_s=0.;saved=[]
    timings={k:0. for k in ('data_wait_wall_s','optimizer_interval_wall_s','checkpoint_io_wall_s','checkpoint_count','source_load_wall_s','resume_verification_wall_s',
        'total_state_restore_wall_s','ready_to_train_wall_s','data_reader_initialization_wall_s','old_data_reader_initialization_wall_s','source_file_sha_wall_s',
        'torch_load_wall_s','model_state_apply_wall_s','optimizer_RNG_apply_wall_s','fixed_probe_wall_s','source_recheck_wall_s')}
    timings['checkpoint_count']=0
    timings['config_validation_wall_s']=config_validation_wall
    with stop_signals() as requested:
      try:
        monitor.preflight();monitor.start();start=time.monotonic()
        if device.type=='cuda':
            if monitor.gpu_info['power_limit_w']!=400.:raise ValueError('Configured400W must remain unchanged')
            snap=monitor.snapshot();external=max(0,snap['gpu_memory_used_bytes']-torch.cuda.memory_reserved(device));cap=min(24*2**30,28*2**30-external-2*2**30)
            if cap<4*2**30:raise MemoryBudgetError('Insufficient conservative allocator room')
            torch.cuda.set_per_process_memory_fraction(cap/monitor.gpu_info['total_memory_bytes'],device)
        reader_start=time.monotonic();data=corpus(c);timings['data_reader_initialization_wall_s']=time.monotonic()-reader_start;source_path=Path(resume or c['source_checkpoint']).resolve()
        if source_path.is_symlink() or source_path.stat().st_uid!=os.getuid():raise ValueError('Owned trusted local full checkpoint required')
        load_start=time.monotonic();source_sha=sha(source_path);timings['source_file_sha_wall_s']=time.monotonic()-load_start
        torch_load_start=time.monotonic();source=load_checkpoint(source_path);timings['torch_load_wall_s']=time.monotonic()-torch_load_start;timings['source_load_wall_s']=time.monotonic()-load_start
        if resume is None and source_sha!=c['source_checkpoint_sha256']:raise ValueError('Original source SHA differs')
        if source['config']['variant']!='A' or source['config']['model_config']!=c['model_config']:raise ValueError('Source A geometry differs')
        if resume is None and (source['checkpoint_kind']!='m56.resume_full.v1' or source['step']!=c['expected_source_step'] or source['counts']['targets']!=c['expected_source_targets']):raise ValueError('Full M56 A-balanced440M source required')
        if resume is not None and (source['checkpoint_kind']!=FULL or source['config']!=c):raise ValueError('Exact M57 Resume config/fullstate differs')
        if resume is not None and (run/'durable.json').exists():
            admitted=read(run/'durable.json')
            if admitted['step']!=source['step'] or admitted['sha256']!=source_sha:raise ValueError('Resume must use latest admitted coherent state')
        if resume is None:
            from training.m56_engine import validate_full_state as validate_prior_full
            prior_proof=validate_prior_full(source);source_numerics={'native_architecture':True,'FP32_model_digest':True,'complete_FP32_Adam':True,'prior_full_state':prior_proof}
            if source['config']['tokenizer_sha256']!=c['tokenizer_sha256'] or source['config']['sequence_length']!=c['sequence_length'] or source['config']['microbatch']!=c['microbatch']:raise ValueError('Source tokenizer/batch/length contract differs')
        else:
            source_numerics=validate_source_numerics(source);validate_full_state(source)
        for name,digest in source['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Original source numerics changed')
        if device.type=='cuda':
            previous=source['environment_fingerprint'];gpu=previous['GPU_identity']
            if previous['torch']!=torch.__version__ or previous['dependencies']!=dependency_fingerprint() or any(gpu[k]!=(monitor.gpu_info or {}).get(k) for k in ('name','uuid','driver_version')):raise ValueError('Source GPU/library identity changed')
        model_apply_start=time.monotonic()
        with torch.device('meta'):model=build_model('A',c['model_config'])
        model.load_state_dict(source['model'],strict=True,assign=True);model.lm_head.weight=model.embed_tokens.weight;model.to(device);manifest=model_manifest(model,'A')
        if manifest['architecture_sha256']!=source['model_manifest']['architecture_sha256'] or device.type=='cuda' and manifest['parameters']['total']!=137_942_672:raise ValueError('Native architecture changed')
        timings['model_state_apply_wall_s']=time.monotonic()-model_apply_start
        groups,partition=adamw_groups(model,c['weight_decay']);optimizer=torch.optim.AdamW(groups,lr=c['schedule']['peak_lr'],betas=(.9,.999),foreach=False)
        if partition!=source['optimizer_parameter_groups']:raise ValueError('Adam parameter names changed')
        verify_start=time.monotonic();optimizer.load_state_dict(source['optimizer']);restore_rng(source['rng'],device);timings['optimizer_RNG_apply_wall_s']=time.monotonic()-verify_start
        checks={'model':_state_equal(_cpu_state(model.state_dict()),source['model']),'Adam':_state_equal(_cpu_state(optimizer.state_dict()),source['optimizer']),
            'RNG':_state_equal(capture_rng(device),source['rng'])}
        probe_start=time.monotonic();checks['fixed_logits']=_state_equal(saved_probe(model,source['probe'],device),source['probe']);timings['fixed_probe_wall_s']=time.monotonic()-probe_start
        checks.update(RNG_after_probe=_state_equal(capture_rng(device),source['rng']),model_digest=tensor_hash(model)==source['model_tensor_sha256'])
        recheck_start=time.monotonic();checks['source_unchanged']=sha(source_path)==source_sha;timings['source_recheck_wall_s']=time.monotonic()-recheck_start
        if not all(checks.values()):raise ValueError('Full-state load differs before migration')
        step=source['step'];counts=copy.deepcopy(source['counts']);fingerprint={'sources':c['source_sha256'],'torch':torch.__version__,'CUDA':torch.version.cuda,'dependencies':dependency_fingerprint(),
            'GPU_identity':{k:(monitor.gpu_info or {}).get(k) for k in ('name','uuid','driver_version')},'cache':CACHE_DIR,'corpus':data.manifest_sha256,'order':data.order,'order_sha256':data.order_sha256,'panels':c['panel_manifest_sha256']}
        if resume is not None:
            if source['environment_fingerprint']!=fingerprint:raise ValueError('Exact Resume environment changed')
            stream=Stream(data,c['microbatch']);stream.load_state_dict(source['data_state'])
            scheduler=Schedule(optimizer,c['schedule']);optimizer.load_state_dict(source['optimizer']);scheduler.load_state_dict(source['scheduler'])
            phase=source['phase_step'];origin_step=source['phase_origin_step'];origin_counts=source['phase_origin_counts'];origin=source['origin_m56'];handoff=source['handoff'];history=source['evaluation_refs'];cuda_s=source['new_cuda_optimizer_s'] or 0.;balance=source['balance_state']
            checks.update(schedule=_state_equal(scheduler.state_dict(),source['scheduler']),Adam_after_schedule=_state_equal(_cpu_state(optimizer.state_dict()),source['optimizer']),
                data_cursor=stream.state_dict()==source['data_state'],counters=step==origin_step+phase)
            if gate is not None and source['handoff']['control_gate']['sha256']!=gate['sha256']:raise ValueError('Positive-control gate changed after initial handoff')
            if not all(checks.values()):raise ValueError('Exact Resume differs')
            for name in ('metrics.jsonl','train_stream.jsonl'):
                p=run/name
                if p.exists():
                    before=p.read_bytes();_recover_online_journal(p,step)
                    if p.read_bytes()!=before:(run/f'recovery-{time.time_ns()}-{name}').write_bytes(before)
            write_json(run/f'resume-{step}.json',{'step':step,'phase_step':phase,'counts':counts,'source':str(source_path),'source_sha256':source_sha,'checks':checks,'all_verified':True})
        else:
            stream,migration=migrate(source,None,data,c['microbatch']);origin_step=step;origin_counts=copy.deepcopy(counts);balance=empty_balance()
            old_scheduler=source['scheduler'];old_lrs=[g['lr'] for g in optimizer.param_groups]
            if device.type=='cuda' and any(lr!=0 for lr in old_lrs):raise ValueError('Expected completed M56 source LR zero')
            source_optimizer_sha=state_digest(source['optimizer']);moment_sha=state_digest(source['optimizer']['state']);scheduler=Schedule(optimizer,c['schedule'])
            if state_digest(_cpu_state(optimizer.state_dict())['state'])!=moment_sha:raise ValueError('New WSD must preserve inherited Adam moments/steps')
            origin={'checkpoint':str(source_path),'sha256':source_sha,'step':step,'counts':copy.deepcopy(counts),'model_tensor_sha256':source['model_tensor_sha256'],
                'historical_retained_cuda_s':None if device.type=='cpu' else (source['historical_cuda_optimizer_s'] or 0.)+(source['new_cuda_optimizer_s'] or 0.),'migration':migration}
            handoff={'kind':'alice.m57.explicit-continuation.v1','checks':checks,'all_verified':True,'source_numerics':source_numerics,'old_scheduler':old_scheduler,'old_optimizer_lrs':old_lrs,'source_rng_sha256':state_digest(source['rng']),
                'new_schedule':scheduler.state_dict(),'data_migration':migration,'source_optimizer_sha256':source_optimizer_sha,'tokenizer_sha256':c['tokenizer_sha256'],'not_exact_M56_schedule_resume':True,'source_Adam_moments_sha256':moment_sha,'new_Adam_moments_sha256':state_digest(_cpu_state(optimizer.state_dict())['state']),'control_gate':gate}
            write_json(run/'config.json',c);write_json(run/'handoff.json',handoff)
        timings['resume_verification_wall_s']=time.monotonic()-verify_start;timings['total_state_restore_wall_s']=time.monotonic()-load_start;del source
        write_json(run/f'environment-{time.time_ns()}.json',{'fingerprint':fingerprint,'manifest':manifest,'source_checkpoint_sha256':source_sha,'pid':pid,'process_start_ticks':ticks,'physical_allowances':{'updates':update_allowance,'targets':target_allowance}})
        progress(step);store=DurableStore(run,c['checkpoint_policy'],protected=[source_path] if resume else []);started_phase=phase
        def budget():
            snap=monitor.snapshot()
            if snap['memory_limit_exceeded']:raise MemoryBudgetError('Physical VRAM exceeded28GiB')
            if time.monotonic()-start>=c['wall_budget_s']:raise TimeoutError('Bounded continuation session exhausted')
        def full_state():
            base={'format_version':1,'checkpoint_kind':FULL,'config':c,'model':_cpu_state(model.state_dict()),'model_manifest':manifest,'model_tensor_sha256':tensor_hash(model),
                'optimizer':_cpu_state(optimizer.state_dict()),'optimizer_parameter_groups':partition,'scheduler':scheduler.state_dict(),'data_state':stream.state_dict(),
                'step':step,'phase_step':phase,'phase_origin_step':origin_step,'phase_origin_counts':origin_counts,'counts':copy.deepcopy(counts),'origin_m56':origin,'handoff':handoff,
                'environment_fingerprint':fingerprint,'source_sha256':c['source_sha256'],'evaluation_refs':history,'new_cuda_optimizer_s':cuda_s if device.type=='cuda' else None,
                'historical_cuda_optimizer_s':origin['historical_retained_cuda_s'],'completed_optimizer_step':True,'balance_state':copy.deepcopy(balance),'counts_semantics':'Cumulative supervised presentations; see original exposures for unique positions.'}
            base['probe']=probe(model,data,device);base['rng']=capture_rng(device);return base
        def durable(reason,final=False):
            before=time.monotonic();state=full_state();snapshot_prepare=time.monotonic()-before
            validation_start=time.monotonic();rng=capture_rng(device);validate_full_state(state)
            if not _state_equal(rng,capture_rng(device)):raise ValueError('Checkpoint validation changed RNG')
            validation_wall=time.monotonic()-validation_start;publication_start=time.monotonic();receipt,io=store.publish(state,final=final,reason=reason);publication_wall=time.monotonic()-publication_start
            if not _state_equal(state['rng'],capture_rng(device)):raise ValueError('Checkpoint publication changed training RNG')
            timings['checkpoint_count']+=1;timings['checkpoint_io_wall_s']+=time.monotonic()-before
            io.update(step=step,phase_step=phase,reason=reason,snapshot_prepare_wall_s=snapshot_prepare,checkpoint_validation_wall_s=validation_wall,
                publication_with_disk_guard_wall_s=publication_wall,complete_save_wall_s=time.monotonic()-before,total_prepare_validate_publish_wall_s=time.monotonic()-before)
            append('checkpoint_io.jsonl',io);saved.append(receipt);return receipt
        def evaluate():
            result=validation(model,c,budget)
            if not math.isfinite(result['primary_ce']):raise FloatingPointError('Nonfinite open validation')
            if result.get('closed_test_opened',False) is not False:raise ValueError('Training cannot evaluate closed panels')
            point={'step':step,'phase_step':phase,'counts':copy.deepcopy(counts),'validation':result}
            directory=run/'evaluations';directory.mkdir(exist_ok=True)
            import uuid
            path=directory/f'targets-{counts["targets"]}-{uuid.uuid4().hex[:12]}.json';write_json(path,point)
            history.append({'step':step,'phase_step':phase,'counts':copy.deepcopy(counts),'path':str(path.resolve()),'sha256':sha(path),'validation':compact_validation(result)})
            write_json(run/'evaluation_index.json',{'evaluations':history,'closed_test_opened':False})
        if c['stage'] in ('source-control','control') and not (run/'causality.json').exists():write_json(run/'causality.json',causality_control(model,data,c['causality_window_index'],device))
        if c['stage'] in ('source-control','control') and not (run/'document_isolation.json').exists():write_json(run/'document_isolation.json',document_isolation_control(model,data,c['causality_window_index'],device))
        if resume is not None and counts['targets'] in c['milestones']:
            from training.m57_checkpoint import pin_milestone
            pin_milestone(run,read(run/'durable.json'),counts['targets'])
        if not history:
            evaluate()
            if c['expected_source_validation_ce'] is not None and abs(history[-1]['validation']['primary_ce']-c['expected_source_validation_ce'])>1e-6:raise ValueError('A-balanced440M validation positive control differs')
        if not (run/'durable.json').exists():
            initial_receipt=durable('phase_origin')
            if counts['targets'] in c['milestones']:
                from training.m57_checkpoint import pin_milestone
                pin_milestone(run,initial_receipt,counts['targets'])
        if c['stage'] in ('source-control','control') and resume is None:
            current=full_state();roundtrip=load_checkpoint(read(run/'durable.json')['checkpoint']);validate_full_state(roundtrip)
            reload_checks={name:_state_equal(current[key],roundtrip[key]) for name,key in [('model','model'),('Adam','optimizer'),('scheduler','scheduler'),('RNG','rng'),('cursor','data_state'),('counts','counts'),('steps','step'),('fixed_logits','probe'),('balance','balance_state')]}
            if not all(reload_checks.values()):raise ValueError('Zero-update full checkpoint roundtrip differs')
            control={'kind':'alice.m57.source-positive-control.v1','passed':True,'optimizer_updates':0,'source_checkpoint_sha256':c['source_checkpoint_sha256'],
                'source_model_tensor_sha256':origin['model_tensor_sha256'],'source_optimizer_sha256':handoff['source_optimizer_sha256'],'tokenizer_sha256':c['tokenizer_sha256'],
                'source_Adam_moments_sha256':handoff['source_Adam_moments_sha256'],'new_Adam_moments_sha256':handoff['new_Adam_moments_sha256'],
                'optimizer_roundtrip_scope':'NewM57 phase after explicit LR replacement; original M56 LR was zero. Adam moments and steps are unchanged.',
                'source_validation_ce':history[0]['validation']['primary_ce'],'expected_source_validation_ce':c['expected_source_validation_ce'],
                'causality':read(run/'causality.json'),'document_isolation':read(run/'document_isolation.json'),
                'zero_update_full_roundtrip':{'passed':True,'checks':reload_checks,'checkpoint_sha256':read(run/'durable.json')['sha256'],
                    'optimizer_sha256_before':state_digest(current['optimizer']),'optimizer_sha256_after':state_digest(roundtrip['optimizer']),
                    'RNG_sha256_before':state_digest(current['rng']),'RNG_sha256_after':state_digest(roundtrip['rng'])},'source_unchanged':sha(c['source_checkpoint'])==c['source_checkpoint_sha256']}
            if not control['source_unchanged']:raise ValueError('Source changed during zero-control')
            roundtrip_hashes=control['zero_update_full_roundtrip']
            if roundtrip_hashes['optimizer_sha256_before']!=roundtrip_hashes['optimizer_sha256_after'] or roundtrip_hashes['RNG_sha256_before']!=roundtrip_hashes['RNG_sha256_after']:raise ValueError('Roundtrip optimizer/RNG hash differs')
            write_json(run/'source_control.json',control);del current,roundtrip
        timings['ready_to_train_wall_s']=time.monotonic()-start
        timings['worker_entry_to_ready_wall_s']=time.monotonic()-entry_started
        write_json(run/f'load_profile-{pid}-{ticks}.json',{'pid':pid,'process_start_ticks':ticks,'resume':resume is not None,'loaded_step':step,'loaded_phase_step':phase,
            'source_checkpoint_sha256':source_sha,'timings_before_first_optimizer':copy.deepcopy(timings),'scope':'Actual measured worker intervals; ready time also includes initial durable/validation/causality. Interpreter/module imports belong to outer supervisor interval.'})
        just_published_milestone=counts['targets'] in c['milestones']
        while phase<c['max_updates']:
            budget()
            if requested['stop']:status='signal_stop';break
            if phase>started_phase and c['pause_after_updates']==phase:status='paused';break
            endpoint=min([c['target_budget']]+[n for n in c['milestones'] if counts['targets']<n<=c['target_budget']])
            cursor_before=stream.state_dict();data_start=time.monotonic();packet=stream.next(endpoint-counts['targets']);wait=time.monotonic()-data_start
            n=packet['meta']['supervised_tokens']
            if physical['completed_optimizer_updates_this_process']+1>update_allowance or physical['supervised_targets_this_process']+n>target_allowance:
                stream.load_state_dict(cursor_before);status='physical_budget_stop';break
            next_balance=advance_balance(balance,packet,counts['targets']+n-origin_counts['targets'],c['data_order'],(c['future_target_budget']-c['expected_source_targets'])//4)
            timings['data_wait_wall_s']+=wait;wall=time.monotonic();events=None
            if device.type=='cuda':events=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True));events[0].record()
            optimizer.zero_grad(set_to_none=True);x=packet['input_ids'].to(device);y=packet['targets'].to(device)
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):value=loss(model(x),y)
            scalar=float(value.detach())
            if not math.isfinite(scalar):raise FloatingPointError('Nonfinite readiness loss')
            value.backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True));clipped=float(torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True))
            lr=optimizer.param_groups[0]['lr'];optimizer.step();scheduler.step();delta_cuda=None
            if events:events[1].record();torch.cuda.synchronize(device);delta_cuda=events[0].elapsed_time(events[1])/1000;cuda_s+=delta_cuda
            elapsed=time.monotonic()-wall;timings['optimizer_interval_wall_s']+=elapsed;step+=1;phase+=1
            delta={'targets':n,'positions':packet['meta']['processed_positions'],'nonpad_inputs':packet['meta']['actual_input_tokens'],'eos':packet['meta']['eos_targets'],'bytes':packet['meta']['target_raw_bytes']}
            for key,v in delta.items():counts[key]+=v
            component_delta,category_delta,kind_delta=selected_components(packet)
            delta.update(narrative_targets=component_delta['narrative'],ordinary_targets=component_delta['ordinary'],shared_targets=component_delta['shared'],replacement_slot_targets=component_delta['replacement'],
                by_domain=selected_metadata(packet)[0],category_targets=category_delta,text_kind_targets=kind_delta)
            balance=next_balance
            if counts['targets']!=stream.trained_tokens or counts['targets']>c['target_budget']:raise ValueError('Actual target count/cursor differs')
            row={'step':step,'phase_step':phase,'counts':copy.deepcopy(counts),'delta':delta,'loss':scalar,'lr_used':lr,'gradient_norm_before_clip':norm,'gradient_norm_after_clip':clipped,
                'data_wait_wall_s':wait,'step_wall_s':elapsed,'step_cuda_optimizer_s':delta_cuda,'new_cuda_optimizer_s':cuda_s if events else None}
            stream_record={'step':step,'phase_step':phase,'targets':counts['targets'],'cursor':stream.state_dict(),'microbatches':[{'meta':packet['meta'],'hashes':packet_hash(packet)}]}
            physical['completed_optimizer_updates_this_process']+=1;physical['supervised_targets_this_process']+=n;physical['processed_positions_this_process']+=delta['positions']
            append(physical_name,{'pid':pid,'process_start_ticks':ticks,**row,'stream':stream_record});progress(step)
            append('train_stream.jsonl',stream_record);append('metrics.jsonl',row)
            just_published_milestone=False
            at_milestone=counts['targets'] in c['milestones']
            if at_milestone or phase==c['max_updates']:evaluate()
            triggers=[]
            if phase in c['force_durable_updates']:triggers.append('forced_step')
            if time.monotonic()-store.last_time>=c['checkpoint_policy']['time_interval_s']:triggers.append('time_interval')
            if step-store.last_step>=c['checkpoint_policy']['step_interval']:triggers.append('step_guard')
            if counts['targets']-store.last_targets>=c['checkpoint_policy']['token_interval']:triggers.append('target_guard')
            if triggers and not at_milestone:durable('+'.join(triggers))
            if at_milestone:
                receipt=durable('quality_milestone',final=counts['targets']==c['target_budget'])
                from training.m57_checkpoint import pin_milestone
                pin_milestone(run,receipt,counts['targets']);just_published_milestone=True
                if counts['targets'] in c['pause_targets'] and phase<c['max_updates']:status='paused';break
            if stop_after_updates and phase-started_phase>=stop_after_updates:status='paused';break
        if phase==c['max_updates'] and counts['targets']!=c['target_budget']:raise ValueError('Finite exact target plan differs at endpoint')
        if c['stage']=='candidate' and counts['targets']==c['future_target_budget'] and device.type=='cuda':
            if counts['targets']-origin_counts['targets']!=20_000_000 or stream.target_offset!=0:raise ValueError('Actual exact20M paired stream endpoint differs')
            if balance['source_fresh_targets']+balance['previously_exposed_targets']+balance['ancestry_unknown_targets']!=20_000_000:raise ValueError('Actual source-exposure accounting incomplete')
            if balance['domain_targets']!=data.manifest['domain_targets']:raise ValueError('Actual paired domain totals differ from frozen data')
            branch=data.manifest['branches'][c['data_order']]
            for actual_key,expected_key in [('source_fresh_targets','source_lineage_new_targets'),('previously_exposed_targets','source_lineage_replayed_targets'),('ancestry_unknown_targets','source_lineage_unknown_targets')]:
                if balance[actual_key]!=branch[expected_key]:raise ValueError('Actual source-lineage counter differs from frozen branch: '+actual_key)
        if status not in ('signal_stop','physical_budget_stop') and (not history or history[-1]['phase_step']!=phase):evaluate()
        receipt=read(run/'durable.json') if just_published_milestone else durable('final_'+status,final=status=='completed')
        summary={'status':status,'variant':'A','stage':c['stage'],'step':step,'phase_step':phase,'phase_origin_counts':origin_counts,'counts':counts,'data_state':stream.state_dict(),
            'origin_m56':origin,'handoff':handoff,'history':history,'durable':receipt,'environment_fingerprint':fingerprint,'source_sha256':c['source_sha256'],'config_sha256':object_sha(c),
            'new_cuda_optimizer_s':cuda_s if device.type=='cuda' else None,'timings_this_process':timings,'physical_process_counts':physical,'resources':monitor.stop(),
            'unique_target_count_claim':False,'balance_state':balance,'counts_semantics':'Cumulative supervised presentations, not all unique positions','Bridge':'disabled','Memory':'disabled','closed_test_opened':False,
            'performance_scope':'Data wait and optimizer/checkpoint wall intervals measured separately. CUDA events bracket submitted optimizer work, not pure kernel execution. Actual GPU utilization/idle belongs to outer NVML evidence; CPU wait is not assumed equal to GPU idle.'}
        write_json(run/f'session_summary-{pid}-{ticks}.json',summary);write_json(run/'summary.json',summary);return summary
      except BaseException as exc:
        write_json(run/'failure.json',{'type':type(exc).__name__,'message':str(exc),'step':step,'phase_step':phase,'counts':counts,'physical_process_counts':physical,'resources':monitor.stop(),
            'partial_optimizer_state_saved':False,'failed_partial_cuda_s':None});raise
