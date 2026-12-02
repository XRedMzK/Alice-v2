"""One final-only oracle readout after development-based candidate pinning."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PROTOCOL=ROOT/'configs/m6_8/final_test_protocol_v1.json'
PROTOCOL_SHA='cd82bbb6dd0d78606b4dc8fd8605dbc1a5cef5b85300ec90820fbcc0eb893e49'
MANIFEST=ROOT/'configs/m6_8/candidate_manifest_v1.json'


def main():
    from training.m68_common import SOURCE,SOURCE_SHA,EVIDENCE,worker_check,ref,read,sha
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();checkpoint=a.checkpoint.absolute();output=a.output.absolute()
    if os.environ.get('M68_JOB')!='1':raise RuntimeError('Bounded M68 supervisor required')
    if output.resolve()!=output or not output.is_relative_to(EVIDENCE) or output.exists():
        raise ValueError('New literal M68 final-test evidence directory required')
    if not MANIFEST.exists():raise RuntimeError('Pin selected candidate using development results before opening final test')
    if sha(PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Frozen final-test protocol changed')
    protocol=read(PROTOCOL);freeze_path=EVIDENCE/'final_test_freeze_v1.json';freeze=read(freeze_path)
    if (freeze['protocol']!=ref(PROTOCOL) or len(protocol['cases'])!=32
            or protocol['never_for_LR_or_checkpoint_selection'] is not True
            or MANIFEST.stat().st_mtime<protocol['created_unix']):
        raise ValueError('Final-only protocol must predate candidate selection')
    manifest_ref=ref(MANIFEST);candidate=read(MANIFEST)
    identity=ref(checkpoint)
    if checkpoint==SOURCE:
        if identity['sha256']!=SOURCE_SHA:raise ValueError('Pinned M67 source SHA differs')
        condition='M67-source'
    else:
        if identity!=candidate['checkpoint']:raise ValueError('Provided checkpoint differs from the development-selected candidate manifest')
        condition='M68-selected-candidate'
    import torch
    from scripts.m68_evaluate import load_candidate
    from training.m68_evaluation import generate_record,objective_score,behavior_summary,write_new,_fourgrams
    from training.m52_generation import ByteLevelCodec,generation_metrics
    from alice.native.tokenizer import NativeTokenizer
    from training.checkpoint import capture_rng,restore_rng,write_json
    from training.engine import _state_equal
    from training.m51_engine import tensor_hash
    from training.resources import ResourceMonitor
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    monitor=ResourceMonitor('cuda:0',max_vram_gib=28,min_free_vram_gib=4);monitor.preflight();monitor.start()
    output.mkdir(parents=True);rows=[];started=time.monotonic();error=None;model=None;rng=None
    result=dict(kind='alice.m68.final-only-oracle-readout.v1',passed=False,condition=condition,
        protocol=ref(PROTOCOL),freeze=ref(freeze_path),selected_candidate_manifest=manifest_ref,
        source_checkpoint=identity,source_code=ref(Path(__file__)),closed_historical_test_opened=False,
        final_oracle_test_opened=True,used_for_LR_or_checkpoint_selection=False,
        no_new_training_or_candidate_selection_after_test=True,optimizer_updates=0,
        Bridge=False,Memory=False,production_activated=False,backend='chunk',precision='bf16',
        generated_outputs_edited=False,oracle_correction_of_generations=False,
        inference_limitation='Historical M652 strict numerical FAIL remains; this test is behavioral only.')
    try:
        worker_check(monitor)
        torch.cuda.set_per_process_memory_fraction(24*1024**3/monitor.gpu_info['total_memory_bytes'])
        attempt=Path(os.environ['M68_ATTEMPT_DIR'])
        write_json(attempt/'worker_progress.json',dict(physical_supervised_targets=0,completed_optimizer_updates=0))
        model,origin=load_candidate(checkpoint,'cuda:0');model.eval()
        before=tensor_hash(model);rng=capture_rng(torch.device('cuda:0'))
        tokenizer=NativeTokenizer(ROOT/protocol['tokenizer']['path']);codec=ByteLevelCodec(tokenizer.path)
        if tokenizer.artifact_hash!=protocol['tokenizer']['sha256']:raise ValueError('Final-test tokenizer changed')
        with (output/'generations.jsonl').open('x') as stream:
            for case in protocol['cases']:
                prompt_ids=[1]+tokenizer.encode_user_text(case['prompt'])
                for settings in protocol['modes']:
                    raw=generate_record(model,prompt_ids,backend='chunk',precision='bf16',
                        max_new_tokens=96,time_limit_s=protocol['max_wall_s_per_case'],
                        check=lambda:worker_check(monitor),
                        **{k:settings[k] for k in ('temperature','top_p','seed')})
                    literal=codec.literal_bytes(raw['token_ids']);text=literal.decode('utf-8',errors='replace')
                    row={**case,**settings,**raw,'prompt_ids':prompt_ids,'text':text,
                        'raw_literal_bytes_hex':literal.hex(),'objective':objective_score(case,text),
                        'metrics':{**generation_metrics(raw['token_ids'],codec,stop_reason=raw['stop_reason'],max_new_tokens=96),**_fourgrams(raw['token_ids'])}}
                    rows.append(row);stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
                    if raw['stop_reason'] not in ('eos','stop','max_new_tokens'):
                        raise TimeoutError('Partial final-test output retained; no reroll')
        pairs=[]
        for mode in ('greedy','top_p'):
            grouped={}
            for row in rows:
                if row['category']=='context_fact' and row['mode']==mode:grouped.setdefault(row['pair'],[]).append(row)
            for pair,related in sorted(grouped.items()):
                related.sort(key=lambda row:row['variant'])
                if len(related)!=2 or related[0]['key']!=related[1]['key'] or related[0]['expected']==related[1]['expected']:
                    raise ValueError('Counterfactual pair schema differs')
                pairs.append(dict(pair=pair,mode=mode,language=related[0]['language'],
                    case_ids=[row['id'] for row in related],both_exact=all(row['objective']['exact_correct'] is True for row in related),
                    both_first_word=all(row['objective']['context_first_word_correct'] is True for row in related),
                    generated_answer_changed=related[0]['text'].strip()!=related[1]['text'].strip(),
                    both_EOS=all(row['stop_reason']=='eos' for row in related)))
        if len(rows)!=64 or len(pairs)!=24:raise ValueError('Final-only denominator differs')
        result.update(status='complete',origin=origin,model_tensor_sha256=before,
            behavior={**behavior_summary(rows),'records':ref(output/'generations.jsonl')},
            by_language={lang:behavior_summary([r for r in rows if r['language']==lang]) for lang in ('ru','en')},
            counterfactual=dict(pair_modes=len(pairs),both_exact=sum(r['both_exact'] for r in pairs),
                both_first_word=sum(r['both_first_word'] for r in pairs),
                generated_answer_changed=sum(r['generated_answer_changed'] for r in pairs),rows=pairs))
    except BaseException as exc:
        error=exc;result.update(status='failed',error=dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if rng is not None:
            restore_rng(rng,torch.device('cuda:0'));result['RNG_restored']=_state_equal(rng,capture_rng(torch.device('cuda:0')))
            result['model_unchanged']=tensor_hash(model)==before
        result.update(completed_outputs=len(rows),wall_s=time.monotonic()-started,resources=monitor.stop())
        result['candidate_manifest_unchanged']=ref(MANIFEST)==manifest_ref
        result['passed']=result.get('status')=='complete' and result.get('model_unchanged') and result.get('RNG_restored') and result['candidate_manifest_unchanged']
        write_new(output/'result.json',result)
    print(json.dumps(dict(passed=result['passed'],condition=condition,completed_outputs=len(rows),behavior=result.get('behavior',{}).get('all'))),flush=True)
    if error:raise error
    if not result['passed']:raise RuntimeError('Final test did not complete reproducibly')


if __name__=='__main__':main()
