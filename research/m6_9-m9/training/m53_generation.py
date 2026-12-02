"""Strict M5.3 readout loading and structural completion checks; no repairs."""
from __future__ import annotations
import ast
import hashlib
import json
import os
from pathlib import Path
import stat

from training.m52_generation import (ByteLevelCodec,MODES,FORBIDDEN_PROTOCOL_IDS,
    aggregate_cases,generation_metrics,sampling_cases)

MAX_NEW_TOKENS=128
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def load_protocol(path):
    document=json.loads(Path(path).read_text())
    if (document.get('stage')!='M5.3' or document.get('frozen_before_GPU_runs') is not True
            or document.get('max_new_tokens')!=MAX_NEW_TOKENS or document.get('repetition_penalty') is not False
            or document.get('modes')!=MODES or len(document.get('prefixes',[]))!=8):
        raise ValueError('M5.3 generation protocol differs from predeclared fixed8/128 settings')
    if len({r['id'] for r in document['prefixes']})!=8:raise ValueError('Unique fixed prefix IDs required')
    return document,sha(path)


def load_model_checkpoint(path,tokenizer_sha256):
    """Owned local model-only snapshot, M52 origin30M or isolated M53 candidate."""
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model,model_manifest
    from training.m52_generation import load_model_checkpoint as legacy
    path=Path(path)
    if path.is_symlink():raise ValueError('Symlink checkpoints are not accepted')
    path=path.resolve();info=path.stat();source_sha=sha(path)
    if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid():
        raise ValueError('Trusted owned local regular checkpoint required')
    state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    if state.get('checkpoint_kind')=='m52.model_only.v1':
        if state['config']['variant'] not in ('A','D') or state['counts']['targets']!=30000000:
            raise ValueError('M5.3 legacy references are only frozen A/D30M')
        del state
        model,metadata=legacy(path,tokenizer_sha256)
        metadata.update(targets=metadata['counts']['targets'],stage='M5.2-frozen30M-reference')
        return model,metadata
    if state.get('checkpoint_kind')!='m53.model_only.v1':raise ValueError('Readout requires an immutable model-only M5.3 snapshot')
    c=state['config'];variant=c['variant']
    if variant not in ('A','D') or c['tokenizer_sha256']!=tokenizer_sha256 or sha(c['tokenizer_path'])!=tokenizer_sha256:
        raise ValueError('Profile/tokenizer mismatch')
    for name,digest in state['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Frozen numerical source differs: '+name)
    if state['source_sha256']!=c['source_sha256']:raise ValueError('Source maps disagree')
    weights=state['model']
    if not torch.equal(weights['embed_tokens.weight'],weights['lm_head.weight']):raise ValueError('Tied output aliases differ')
    if any(not torch.isfinite(value).all() for value in weights.values() if torch.is_floating_point(value)):
        raise FloatingPointError('Nonfinite snapshot values')
    with torch.device('meta'):model=build_model(variant,c['model_config'])
    model.load_state_dict(weights,strict=True,assign=True);model.lm_head.weight=model.embed_tokens.weight
    actual=model_manifest(model,variant);saved=state['model_manifest']
    if (actual['architecture_sha256']!=saved['architecture_sha256'] or actual['tensors']!=saved['tensors']
            or actual['parameters']['total']!=saved['parameters']['total']):raise ValueError('Architecture/shape manifest differs')
    digest=tensor_hash(model)
    if digest!=state['model_tensor_sha256']:raise ValueError('Saved tensor digest differs')
    if sha(path)!=source_sha:raise ValueError('Checkpoint file changed during readout load')
    model.eval()
    return model,{'variant':variant,'stage':'M5.3-continuation','model_seed':5150,'targets':state['counts']['targets'],
        'checkpoint':str(path),'checkpoint_sha256':source_sha,'checkpoint_kind':state['checkpoint_kind'],
        'model_tensor_sha256_before':digest,'architecture_sha256':actual['architecture_sha256'],
        'new_cuda_optimizer_s':state['new_cuda_optimizer_s'],'historical_retained_cuda_s':state['historical_cuda_optimizer_s'],
        'clock_scope':state['clock_scope'],'origin_m52':state['origin_m52']}


def structural_metrics(prefix,suffix,domain):
    """Lexical/syntax completion only; generated code is never executed."""
    combined=prefix+suffix;result={'terminal_text_punctuation':bool(suffix.rstrip()) and suffix.rstrip()[-1] in '.!?…',
        'semantic_coherence_score':None,'generated_code_executed':False}
    if domain=='code':
        try:ast.parse(combined);result['python_ast_parse']=True
        except (SyntaxError,ValueError,RecursionError,MemoryError):result['python_ast_parse']=False
        result['completion_scope']='Python parser accepts full prefix+suffix; this is syntax only, not semantic correctness'
    elif domain=='cpp':
        # Lexer ignores quoted strings, char literals and comments. No compiler,
        # preprocessor, imports or generated subprocess is invoked.
        stack=[];state='normal';escape=False;i=0;bad=False
        while i<len(combined):
            ch=combined[i];nxt=combined[i+1] if i+1<len(combined) else ''
            if state=='line':
                if ch=='\n':state='normal'
            elif state=='block':
                if ch=='*' and nxt=='/':state='normal';i+=1
            elif state in ('string','char'):
                if escape:escape=False
                elif ch=='\\':escape=True
                elif ch==('"' if state=='string' else "'"):state='normal'
            elif ch=='/' and nxt=='/':state='line';i+=1
            elif ch=='/' and nxt=='*':state='block';i+=1
            elif ch=='"':state='string'
            elif ch=="'":state='char'
            elif ch in '({[':stack.append(ch)
            elif ch in ')}]':
                if not stack or stack.pop()!={')':'(',']':'[','}':'{'}[ch]:bad=True
            i+=1
        result.update(cpp_delimiters_closed=not stack and not bad and state in ('normal','line'),
                      cpp_unclosed_delimiters=len(stack),cpp_lexical_end_state=state,
                      completion_scope='Approximate lexical delimiter/comment/string closure; not C++ compilation or semantic proof')
    else:result['completion_scope']='Terminal punctuation only; semantic coherence assessed separately from CE'
    return result
