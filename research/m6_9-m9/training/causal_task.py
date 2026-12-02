"""Document-local causal language modelling for the existing Native engine.

All nonpadding next-token labels, including document EOS, contribute to CE.
There is no conversation serialization, response mask, Bridge or Memory.
Corpus byte weights come from original ByteLevel pieces, never token decoding.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
DEFAULTS={'manifest_path':None,'tokenizer_path':str(ROOT/'models/m3_tokenizer/tokenizer.json'),
    'manifest_sha256':None,'tokenizer_sha256':None,'source_sha256':None,'split_counts':None,
    'sampler_seed':5050,'train_window_limit':None,'validation_window_limit':None,
    'train_eval_windows':24,'token_budget':None,'wall_time_budget_s':1200.}
SOURCES=('training/causal_task.py','training/m50_corpus.py','training/engine.py','training/config.py',
    'alice/native/model.py','alice/native/tokenizer.py')


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def bind_config(value,native_vocabulary,sequence_length):
    if not isinstance(value,dict) or set(value)-set(DEFAULTS):raise ValueError('Unknown clm_data configuration fields')
    out={**DEFAULTS,**copy.deepcopy(value)}
    for name in ('manifest_path','tokenizer_path'):
        if not isinstance(out[name],str) or not out[name].strip():raise ValueError('clm_data.'+name+' is required')
        path=Path(out[name]).resolve()
        if path.is_dir():path=path/'manifest.json'
        if not path.is_file():raise ValueError('Missing clm_data.'+name)
        out[name]=str(path)
        digest=sha(path);field=name.replace('_path','_sha256')
        if out[field] is not None and out[field]!=digest:raise ValueError('CLM '+field+' changed')
        out[field]=digest
    for key in ('train_window_limit','validation_window_limit','token_budget'):
        if out[key] is not None and (type(out[key]) is not int or out[key]<1):raise ValueError('Invalid CLM '+key)
    if out['token_budget'] is not None and out['token_budget']>10_000_000:raise ValueError('CLM pilot hard cap is10M actual supervised tokens')
    if type(out['wall_time_budget_s']) not in (int,float) or not math.isfinite(out['wall_time_budget_s']) or out['wall_time_budget_s']<=0:
        raise ValueError('Finite positive CLM measured wall-time budget required')
    if type(out['sampler_seed']) is not int or not 0<=out['sampler_seed']<2**32:raise ValueError('Invalid CLM sampler seed')
    if type(out['train_eval_windows']) is not int or out['train_eval_windows']<1:raise ValueError('Invalid fixed train-panel size')
    from alice.native.tokenizer import NativeTokenizer
    tokenizer=NativeTokenizer(out['tokenizer_path'])
    if tokenizer.vocab_size>native_vocabulary:raise ValueError('CLM tokenizer exceeds Core vocabulary')
    from .m50_corpus import CLMCorpus
    counts={}
    for split,limit in (('train',out['train_window_limit']),('validation',out['validation_window_limit'])):
        corpus=CLMCorpus(out['manifest_path'],split=split,sequence_length=sequence_length,
            seed=out['sampler_seed'],window_limit=limit)
        if corpus.tokenizer.artifact_hash!=tokenizer.artifact_hash:raise ValueError('CLM corpus/tokenizer identity differs')
        counts[split]=len(corpus)
        if not counts[split]:raise ValueError('Empty CLM split')
    if out['split_counts'] is not None and out['split_counts']!=counts:raise ValueError('CLM window counts changed')
    out['split_counts']=counts
    sources={name:sha(ROOT/name) for name in SOURCES}
    if out['source_sha256'] is not None and out['source_sha256']!=sources:raise ValueError('CLM numerical/data source changed')
    out['source_sha256']=sources
    return out


def corpus(config,split):
    from .m50_corpus import CLMCorpus
    data=config['clm_data'];limit=data['train_window_limit'] if split=='train' else data['validation_window_limit'] if split=='validation' else None
    return CLMCorpus(data['manifest_path'],split=split,sequence_length=config['task']['sequence_length'],
        seed=data['sampler_seed'],window_limit=limit)


def loss(logits,targets):
    if logits.ndim!=3 or targets.ndim!=2 or logits.shape[:2]!=targets.shape:raise ValueError('CLM requires logits[B,L,V], shifted labels[B,L]')
    if not bool(targets.ne(-100).any()):raise ValueError('CLM batch has no supervised next tokens')
    return F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.reshape(-1),ignore_index=-100)


def trim_packet(packet,remaining):
    """Keep actual causal labels in row order without crossing the token cap."""
    packet={**packet,'targets':packet['targets'].clone(),'target_bytes':packet['target_bytes'].clone(),
        'meta':copy.deepcopy(packet['meta'])}
    valid=packet['targets'].reshape(-1).ne(-100).nonzero().flatten()
    if remaining is not None:
        if type(remaining) is not int or remaining<1:raise ValueError('Positive remaining CLM token budget required')
        removed=valid[remaining:]
        packet['targets'].reshape(-1)[removed]=-100;packet['target_bytes'].reshape(-1)[removed]=0
    mask=packet['targets'].ne(-100);packet['target_bytes'].masked_fill_(~mask,0)
    meta=packet['meta'];meta['supervised_tokens']=int(mask.sum());meta['target_raw_bytes']=int(packet['target_bytes'].sum())
    meta['processed_positions']=packet['input_ids'].numel();meta['budget_masked_targets']=len(valid)-meta['supervised_tokens']
    for i,row in enumerate(meta['rows']):
        row['target_count']=int(mask[i].sum());row['raw_target_bytes']=int(packet['target_bytes'][i].sum())
    assert meta['supervised_tokens']>0
    return packet


class CLMBatchStream:
    def __init__(self,config):
        self.config=config;self.corpus=corpus(config,'train');self.batch_index=0
        self.batch_size=config['training']['batch_size'];self.last_packet=None

    def next_packet(self,remaining=None):
        packet=trim_packet(self.corpus.batch(self.batch_index,self.batch_size),remaining)
        self.batch_index+=1;self.last_packet=packet;return packet

    def next_batch(self):
        packet=self.next_packet();return packet['input_ids'],packet['targets']

    def state_dict(self):
        data=self.config['clm_data']
        return {'kind':'causal_lm.document_windows.v1','manifest_sha256':data['manifest_sha256'],
            'sequence_length':self.config['task']['sequence_length'],'batch_size':self.batch_size,
            'sampler_seed':data['sampler_seed'],'window_limit':data['train_window_limit'],'batch_index':self.batch_index}

    def load_state_dict(self,state):
        expected=self.state_dict();expected['batch_index']=state.get('batch_index')
        if state!=expected or type(state['batch_index']) is not int or state['batch_index']<0:raise ValueError('CLM sampler state differs')
        self.batch_index=state['batch_index']


def _batch_windows(corpus_,indices):
    records=[corpus_.window(i) for i in indices]
    return {'input_ids':torch.stack([r['input_ids'] for r in records]),'targets':torch.stack([r['targets'] for r in records]),
        'target_bytes':torch.stack([r['target_bytes'] for r in records]),'meta':{'rows':[r['meta'] for r in records]}}


def _measures(acc):
    n=acc['supervised_tokens'];ce=acc['nll_sum']/n if n else None;byte_count=acc['target_raw_bytes']
    return {**acc,'ce':ce,'perplexity':math.exp(ce) if ce is not None and ce<700 else None,
        'bits_per_utf8_byte':acc['nll_sum']/math.log(2)/byte_count if byte_count else None}


def evaluate(model,corpus_,*,batch_size,device,autocast_bf16,window_limit=None,check_budget=None):
    count=min(len(corpus_),window_limit) if window_limit else len(corpus_)
    accum={domain:{'nll_sum':0.,'supervised_tokens':0,'target_raw_bytes':0,'eos_targets':0,'windows':0,
        'processed_positions':0,'actual_input_tokens':0} for domain in ('ru','en','code')}
    documents={domain:set() for domain in accum}
    previous=model.training;model.eval()
    try:
        with torch.no_grad():
            for start in range(0,count,batch_size):
                if check_budget:check_budget()
                packet=_batch_windows(corpus_,range(start,min(start+batch_size,count)))
                x=packet['input_ids'].to(device);y=packet['targets'].to(device)
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and autocast_bf16):
                    logits=model(x);nll=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100,reduction='none').reshape(y.shape)
                nll=nll.detach().double().cpu();mask=packet['targets'].ne(-100)
                for index,row in enumerate(packet['meta']['rows']):
                    domain=row['domain'];part=accum[domain];part['nll_sum']+=float(nll[index].sum())
                    documents[domain].add(row['doc_id'])
                    part['supervised_tokens']+=int(mask[index].sum());part['target_raw_bytes']+=int(packet['target_bytes'][index].sum())
                    part['eos_targets']+=int(packet['targets'][index].eq(2).sum());part['windows']+=1
                    part['processed_positions']+=packet['input_ids'].shape[1]
                    part['actual_input_tokens']+=int(packet['input_ids'][index].ne(0).sum())
    finally:model.train(previous)
    total={key:sum(part[key] for part in accum.values()) for key in next(iter(accum.values()))}
    return {'total':{**_measures(total),'documents':len(set().union(*documents.values()))},
        'by_domain':{d:{**_measures(a),'documents':len(documents[d])} for d,a in accum.items()},
        'document_ids_by_domain':{d:sorted(ids) for d,ids in documents.items()},
        'scope':'Document-local all-target causal CE; EOS contributes NLL and0 UTF8 bytes. Literal target-byte pieces counted exactly.',
        'manifest_sha256':corpus_.manifest_sha256,'window_count':count}


def tensor_hash(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        value=tensor.detach().cpu().contiguous();h.update(name.encode()+b'\0');h.update(str(value.dtype).encode()+b'\0')
        h.update(json.dumps(list(value.shape)).encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def probe(model,corpus_,device,autocast_bf16):
    record=corpus_.window(0);ids=record['input_ids'][:min(32,int(record['targets'].ne(-100).sum()))].clone()
    previous=model.training;model.eval()
    try:
        with torch.no_grad(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and autocast_bf16):
            logits=model(ids[None].to(device),logits_to_keep=1).detach().cpu().clone()
    finally:model.train(previous)
    return {'input_ids':ids,'logits':logits,'doc_id':record['meta']['doc_id'],'domain':record['meta']['domain'],
        'scope':'fixed document-local prefix, last-position full-vocabulary logits; no generation or sampler advance'}
