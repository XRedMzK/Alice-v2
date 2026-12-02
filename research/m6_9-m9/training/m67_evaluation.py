"""Immutable M6.7 readouts on the unchanged ancestry-safe M6.4 panels.

Accepts the already loaded production A model. It never loads an experimental
Core, changes optimizer state, reads closed test arrays or edits generated text.
"""
from pathlib import Path
import json
import os
import time

from training.m67_common import ROOT, EVIDENCE, ref, sha, worker_check

PLAN=ROOT/'configs/m6_4/eval_plan_v2.json'
PLAN_SHA='17b2dc319542e609b70c1024749f8db4831c17ad2029b749ec3f8b2c018da74a'
CONTEXT_BINS=((1,64),(65,256),(257,512),(513,1024))


def _write_new(path,value):
    from training.checkpoint import atomic_write
    if path.exists():raise FileExistsError('Immutable readout already exists: '+str(path))
    body=(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    atomic_write(path,lambda handle:handle.write(body))


def _context_buckets(writer,primary_names):
    """Aggregate saved actual per-target NLL; never add model forwards."""
    import numpy as np
    from training.m53_diagnostics import measure
    totals={f'{lo}-{hi}':dict(nll=0.,targets=0,bytes=0)for lo,hi in CONTEXT_BINS}
    by_domain={domain:{key:dict(nll=0.,targets=0,bytes=0)for key in totals}for domain in ('ru','en','code')}
    captured=0
    for record in writer.records:
        prefix,_,name=record['label'].partition('/')
        if prefix!='ordinary' or name not in primary_names:continue
        with np.load(writer.root/record['path'],allow_pickle=False)as arrays:
            y,nll,byte_weights=arrays['targets'],arrays['nll'],arrays['target_bytes']
            for row,metadata in enumerate(record['metadata']):
                captured+=int((y[row]!=-100).sum())
                for lo,hi in CONTEXT_BINS:
                    begin,end=lo-1,min(hi,y.shape[1])
                    valid=y[row,begin:end]!=-100
                    delta=dict(nll=float(nll[row,begin:end][valid].sum()),targets=int(valid.sum()),
                               bytes=int(byte_weights[row,begin:end][valid].sum()))
                    for output in (totals[f'{lo}-{hi}'],by_domain[metadata['domain']][f'{lo}-{hi}']):
                        for key,value in delta.items():output[key]+=value
    def measured(value):return measure(value['nll'],value['targets'],value['bytes'])
    return dict(primary_targets=captured,by_local_context_tokens={key:measured(value)for key,value in totals.items()},
        by_domain={domain:{key:measured(value)for key,value in bins.items()}for domain,bins in by_domain.items()},
        scope='Actual causal-context token count within each document-local T1024 window. Different position bins contain different gold tokens; this is not a paired truncation experiment. No extra forwards or gold-dependent model input.')


def evaluate(model,output_dir,monitor,*,new_targets,generate_text=True):
    """Return a full immutable readout; preserve caller RNG and training mode."""
    import torch
    from alice.native.generation import generate
    from alice.native.tokenizer import NativeTokenizer
    from training.checkpoint import capture_rng,restore_rng
    from training.engine import _state_equal
    from training.m51_engine import tensor_hash
    from training.m52_generation import ByteLevelCodec,generation_metrics,sampling_cases
    from training.m53_diagnostics import measure
    from training.m55_evaluation import evaluate_panels
    from training.m57_evaluation import evaluate_narrative
    from training.m57_generation import structural_metrics
    from training.m64_eval import (load_plan,safe_panels,IndependentPanels,evaluate_independent,
        _checked_ref,RawForwardWriter,capture_panels,generation_diagnostics,aggregate_generations)
    from scripts.run_m64_eval import education_subset
    if type(new_targets)is not int or not 0<=new_targets<=999_999_976:
        raise ValueError('M67 target coordinate required')
    if type(generate_text)is not bool:raise ValueError('Typed generation flag required')
    directory=Path(output_dir).absolute()
    if directory.resolve()!=directory or not directory.is_relative_to(EVIDENCE):
        raise ValueError('Literal M67 evidence output directory required')
    if directory.exists():raise FileExistsError('Readout directory is immutable: '+str(directory))
    if sha(PLAN)!=PLAN_SHA:raise ValueError('Historical frozen evaluation plan differs')
    device=next(model.parameters()).device
    if device.type!='cuda':raise ValueError('Actual M67 CUDA readout required')
    if getattr(model,'bridge_reader',None)is not None:raise ValueError('Bridge must remain disabled')
    worker_check(monitor)
    directory.mkdir(parents=True,exist_ok=False)
    before_rng=capture_rng(device);was_training=model.training;before_weights=tensor_hash(model)
    began=time.monotonic();failure=None;generation_rows=[]
    result=dict(kind='alice.m67.validation-generation-readout.v1',stage='M6.7',status='initializing',
        new_targets=new_targets,inherited_targets=400_000_000,cumulative_targets=400_000_000+new_targets,
        evaluation_plan=ref(PLAN),optimizer_updates=0,closed_test_opened=False,
        Bridge=False,Memory=False,production_activated=False,generated_text_edited=False,
        numerical_limitations='Production fused/chunk and cache consistency FAIL M6.5.2 remains unresolved; full-prefix generation can cross the dispatch threshold. This readout is not a numerical gate PASS.',
        code=ref(Path(__file__)))
    writer=RawForwardWriter(directory/'targets-raw')
    def check():
        worker_check(monitor)
        return False
    model.eval()
    try:
        plan,protocol=load_plan(PLAN)
        ordinary,narrative,ancestry=safe_panels(plan)
        independent=IndependentPanels(_checked_ref(plan['independent_manifest']))
        result.update(ancestry=plan['ancestry'],panels={key:plan[key]for key in ('ordinary_manifest','narrative_manifest','independent_manifest')})
        batch_size=plan['batch_size']
        with capture_panels(model,ordinary,writer,'ordinary',batch_size):
            result['evaluation']=evaluate_panels(model,ordinary,device=device,batch_size=batch_size,check=check)
        primary_names=result['evaluation']['selection_panels']
        primary=[row for row in result['evaluation']['window_records']if row['panel']in primary_names]
        result['evaluation']['primary_micro']=measure(sum(row['nll_sum']for row in primary),
            sum(row['targets']for row in primary),sum(row['bytes']for row in primary))
        result['macro_ce']=result['evaluation']['primary_ce']
        result['by_domain']={domain:values['ce']for domain,values in result['evaluation']['by_domain_primary'].items()}
        result['primary_bpb']=result['evaluation']['primary_micro']['bpb']
        with capture_panels(model,narrative,writer,'narrative',batch_size):
            result['narrative']=evaluate_narrative(model,narrative,device=device,batch_size=batch_size,check=check)
        result['narrative_ce']=result['narrative']['primary_ce']
        with capture_panels(model,independent,writer,'independent',batch_size):
            result['independent_source']=evaluate_independent(model,independent,device=device,batch_size=batch_size,check=check)
        result['education']=education_subset(plan,result['independent_source'])
        result['context_buckets']=_context_buckets(writer,primary_names)
        if result['context_buckets']['primary_targets']!=result['evaluation']['primary_micro']['targets']:
            raise ValueError('Context bucket count differs from actual primary readout')
        cases_path=directory/'generations.jsonl'
        if generate_text:
            tokenizer_path=_checked_ref(plan['tokenizer'])
            tokenizer,codec=NativeTokenizer(tokenizer_path),ByteLevelCodec(tokenizer_path)
            with cases_path.open('x')as handle:
                for case in sampling_cases({**protocol,'modes':plan['modes']}):
                    check()
                    outcome=generate(model,torch.tensor([case['prompt_ids']],device=device),plan['max_new_tokens'],
                        valid_token_ids=[2,6,*range(7,tokenizer.vocab_size)],temperature=case['temperature'],
                        top_p=case['top_p'],top_k=0,seed=case['seed'],time_limit_s=90.,cancelled=check)
                    tokens=list(outcome.token_ids);literal=codec.literal_bytes(tokens);text=literal.decode('utf-8',errors='replace')
                    metrics=generation_metrics(tokens,codec,stop_reason=outcome.stop_reason,max_new_tokens=plan['max_new_tokens'])
                    metrics.update(generation_diagnostics(case,tokens,text))
                    row={**case,'prompt_text':case['text'],'token_ids':tokens,'text':text,'raw_literal_bytes_hex':literal.hex(),
                        'stop_reason':outcome.stop_reason,'elapsed_s':outcome.elapsed_s,
                        'case_complete':outcome.stop_reason in('eos','stop','max_new_tokens'),'metrics':metrics,
                        'structural_completion':structural_metrics(case['text'],text,case['domain'])}
                    generation_rows.append(row)
                    handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');handle.flush();os.fsync(handle.fileno())
                    if metrics['forbidden_protocol_ids']:raise ValueError('Forbidden generation protocol ID')
                    if not row['case_complete']:raise TimeoutError('Finite generation case stopped; partial literal output preserved')
            if len(generation_rows)!=34:raise ValueError('Expected all17 frozen prompts in both decoding modes')
            result['generation']=dict(actual_cases=len(generation_rows),aggregate=aggregate_generations(generation_rows),
                cases=ref(cases_path),full_vocabulary_logits_retained=False,cache_used=False,
                decoding='Unchanged Native full-prefix generation, greedy and seeded top-p; 96newtokens/case, no repetition penalty, text repair or reroll.')
        else:result['generation']=dict(actual_cases=0,requested=False)
        result['status']='complete'
    except BaseException as error:
        failure=error;result.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
    finally:
        model.train(was_training);restore_rng(before_rng,device)
        result['RNG_restored']=_state_equal(before_rng,capture_rng(device))
        result['training_mode_restored']=model.training==was_training
        result['model_weights_unchanged']=tensor_hash(model)==before_weights
        result['model_tensor_sha256']=before_weights
        result['elapsed_s']=time.monotonic()-began
        result['target_arrays']=dict(directory=str(writer.root.relative_to(ROOT)),files=len(writer.records),
            index=ref(writer.root/'index.jsonl')if (writer.root/'index.jsonl').exists()else None,
            retained='Per-target input/gold/NLL/argmax/EOSlogit/local4gram/bytes; no full vocabulary tensor')
        if generation_rows and 'generation'not in result:
            result['generation']=dict(actual_cases=len(generation_rows),cases=ref(directory/'generations.jsonl'),complete=False)
        result['passed']=result['status']=='complete'and result['RNG_restored']and result['training_mode_restored']and result['model_weights_unchanged']
        _write_new(directory/'readout.json',result)
    if failure:raise failure
    if not result['passed']:raise RuntimeError('Evaluation changed caller state')
    return result
