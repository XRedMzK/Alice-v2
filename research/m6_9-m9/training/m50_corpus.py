"""Manifest-bound authentic-text causal LM windows, isolated by document.

Byte denominators count original UTF-8 bytes represented by ByteLevel token
pieces, including fragments of multibyte code points. Partial-token decoding is
never used to estimate bytes. There is no chat serialization or answer mask.
"""
from __future__ import annotations
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from alice.native.tokenizer import NativeTokenizer

ROOT=Path(__file__).resolve().parents[1]
TOKENIZER=ROOT/'models/m3_tokenizer/tokenizer.json'
TOKENIZER_SHA256='e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'
VERSION='alice.m50.authentic-clm-corpus.v1'
DOMAINS=('ru','en','code')
DOMAIN_CYCLE=('ru','en','ru','en','code')


def sha(path):
    with Path(path).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()


def token_byte_lengths(tokenizer):
    """ByteLevel vocabulary characters each encode exactly one original byte."""
    backend=tokenizer.tokenizer if hasattr(tokenizer,'tokenizer') else tokenizer
    if not hasattr(backend,'get_vocab'):
        backend=tokenizer._tokenizer
    # GPT-2's reversible byte->Unicode alphabet, used by Tokenizers ByteLevel.
    visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
    values=visible[:];extra=0
    for byte in range(256):
        if byte not in visible:visible.append(byte);values.append(256+extra);extra+=1
    alphabet={chr(cp):b for b,cp in zip(visible,values)}
    vocab=backend.get_vocab();lengths=np.zeros(len(vocab),dtype=np.uint16)
    for piece,idx in vocab.items():
        if idx<7:continue
        if not piece or any(c not in alphabet for c in piece):raise ValueError('Non-ByteLevel vocabulary piece')
        lengths[idx]=len(piece)
    return lengths


def corpus_identity(root):
    path=Path(root)
    path=path/'manifest.json' if path.is_dir() else path
    return {'manifest_sha256':sha(path),'tokenizer_sha256':TOKENIZER_SHA256,
        'corpus_source_sha256':sha(Path(__file__))}


def interleaved_windows(per_domain):
    """Ordered 40/40/20 prefix; after one domain ends, exhaust the others."""
    cursors={d:0 for d in DOMAINS};result=[]
    while any(cursors[d]<len(per_domain[d]) for d in DOMAINS):
        for domain in DOMAIN_CYCLE:
            if cursors[domain]<len(per_domain[domain]):
                result.append(per_domain[domain][cursors[domain]]);cursors[domain]+=1
    return result


class CLMCorpus:
    def __init__(self,root,split='train',sequence_length=256,seed=5000,window_limit=None):
        if split not in ('train','validation','test'):raise ValueError('Unknown document split')
        if type(sequence_length) is not int or sequence_length<2:raise ValueError('CLM window length must be>=2')
        if window_limit is not None and (type(window_limit) is not int or window_limit<1):raise ValueError('Positive window cap required')
        path=Path(root);self.manifest_path=path/'manifest.json' if path.is_dir() else path
        self.root=self.manifest_path.parent.resolve();self.manifest_sha256=sha(self.manifest_path)
        self.manifest=json.loads(self.manifest_path.read_text())
        if self.manifest.get('kind')!=VERSION or self.manifest['tokenizer']['sha256']!=TOKENIZER_SHA256:
            raise ValueError('Unknown corpus/tokenizer identity')
        if sha(TOKENIZER)!=TOKENIZER_SHA256:raise ValueError('Production tokenizer changed')
        self.tokenizer=NativeTokenizer(TOKENIZER);self.split=split;self.sequence_length=sequence_length;self.seed=seed
        self.corpus_source_sha256=sha(Path(__file__));self.tokenizer_sha256=TOKENIZER_SHA256
        self.documents=[d for d in self.manifest['documents'] if d['split']==split]
        if not self.documents or any(d['domain'] not in DOMAINS for d in self.documents):raise ValueError('Missing domain-tagged documents')
        self.document_ids=[d['id'] for d in self.documents];self._arrays={}
        per_doc={d:[] for d in DOMAINS}
        for index,doc in enumerate(self.documents):
            chunks=[(index,start,min(sequence_length,doc['sequence_tokens']-1-start))
                for start in range(0,doc['sequence_tokens']-1,sequence_length)]
            per_doc[doc['domain']].append(chunks)
        # Capped validation must cover independent documents, not only the
        # first long article. Full windows still cover every target once.
        per={d:[] for d in DOMAINS}
        for domain,documents in per_doc.items():
            for depth in range(max((len(chunks) for chunks in documents),default=0)):
                per[domain].extend(chunks[depth] for chunks in documents if depth<len(chunks))
        self.windows=interleaved_windows(per)
        if window_limit is not None:self.windows=self.windows[:window_limit]
        self.window_limit=window_limit
        if not self.windows:raise ValueError('Empty CLM windows')
        self._by_domain={d:[i for i,w in enumerate(self.windows) if self.documents[w[0]]['domain']==d] for d in DOMAINS}
        self._cycle=list(DOMAIN_CYCLE);random.Random(self.seed).shuffle(self._cycle)
        self.info={'split':split,'documents':len(self.documents),'windows':len(self.windows),'sequence_length':sequence_length,
            'manifest_sha256':self.manifest_sha256,'tokenizer_sha256':self.tokenizer_sha256,
            'domain_sampler':'40/40/20 indexed private permutations' if split=='train' and window_limit is None else 'ordered document windows',
            'window_limit':window_limit,'seed':seed,
            'selected_documents_by_domain':{d:len({w[0] for w in self.windows if self.documents[w[0]]['domain']==d}) for d in DOMAINS},
            'selected_windows_by_domain':{d:len(self._by_domain[d]) for d in DOMAINS},
            'selected_supervised_targets_by_domain':{d:sum(w[2] for w in self.windows if self.documents[w[0]]['domain']==d) for d in DOMAINS},
            'window_order':'round-robin documents within domain, then40/40/20domain interleave'}

    def __len__(self):return len(self.windows)

    def _load(self,index):
        if index not in self._arrays:
            doc=self.documents[index];path=(self.root/doc['tokens_path']).resolve()
            if not path.is_relative_to(self.root) or sha(path)!=doc['tokens_sha256']:raise ValueError('Document token cache differs')
            with np.load(path,allow_pickle=False) as f:
                ids=f['ids'].astype(np.int64);byte_counts=f['byte_counts'].astype(np.int64)
            if (len(ids)!=doc['sequence_tokens'] or ids[0]!=1 or ids[-1]!=2 or len(ids)!=len(byte_counts)
                    or int(byte_counts.sum())!=doc['utf8_bytes'] or byte_counts[0] or byte_counts[-1]):raise ValueError('Invalid document-local token/byte cache')
            if (ids<0).any() or (ids>=32768).any() or (ids[1:-1]<7).any() or (byte_counts<0).any():raise ValueError('Invalid corpus token/byte range')
            self._arrays[index]=(ids,byte_counts)
        return self._arrays[index]

    def window(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError('CLM window index outside split')
        doc_index,start,count=self.windows[index];doc=self.documents[doc_index];ids,byte_counts=self._load(doc_index)
        x=torch.zeros(self.sequence_length,dtype=torch.long);y=torch.full_like(x,-100);b=torch.zeros_like(x)
        x[:count]=torch.from_numpy(ids[start:start+count].copy())
        y[:count]=torch.from_numpy(ids[start+1:start+1+count].copy())
        b[:count]=torch.from_numpy(byte_counts[start+1:start+1+count].copy())
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':{'doc_id':doc['id'],'domain':doc['domain'],
            'window_index':index,'input_start':start,'target_start':start+1,'target_count':count,
            'raw_target_bytes':int(b.sum()),'true_length':count,'source_text_sha256':doc['text_sha256']}}

    @lru_cache(maxsize=24)
    def _permutation(self,domain,epoch):
        indices=self._by_domain[domain][:]
        seed=int.from_bytes(hashlib.sha256(f'{self.manifest_sha256}:{self.seed}:{domain}:{epoch}'.encode()).digest(),'big')
        random.Random(seed).shuffle(indices);return indices

    def _training_index(self,position):
        if self.window_limit is not None:return position%len(self)
        domain=self._cycle[position%5]
        if not self._by_domain[domain]:raise ValueError('Balanced training requires every domain')
        rank=(position//5)*self._cycle.count(domain)+self._cycle[:position%5].count(domain)
        epoch,offset=divmod(rank,len(self._by_domain[domain]));return self._permutation(domain,epoch)[offset]

    def batch(self,batch_index,microbatch_size):
        if type(batch_index) is not int or batch_index<0 or type(microbatch_size) is not int or microbatch_size<1:
            raise ValueError('Invalid indexed CLM batch')
        entries=[]
        for i in range(microbatch_size):
            position=batch_index*microbatch_size+i
            if self.split=='train':entries.append(self.window(self._training_index(position)))
            elif position<len(self):entries.append(self.window(position))
            else:
                entries.append({'input_ids':torch.zeros(self.sequence_length,dtype=torch.long),
                    'targets':torch.full((self.sequence_length,),-100,dtype=torch.long),
                    'target_bytes':torch.zeros(self.sequence_length,dtype=torch.long),
                    'meta':{'doc_id':None,'domain':None,'target_count':0,'raw_target_bytes':0,'true_length':0,'padding_row':True}})
        x=torch.stack([e['input_ids'] for e in entries]);y=torch.stack([e['targets'] for e in entries]);b=torch.stack([e['target_bytes'] for e in entries])
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':{'rows':[e['meta'] for e in entries],
            'supervised_tokens':int(y.ne(-100).sum()),'processed_positions':int(x.numel()),
            'actual_input_tokens':sum(e['meta']['true_length'] for e in entries),'target_raw_bytes':int(b.sum()),
            'batch_index':batch_index,'seed':self.seed,'manifest_sha256':self.manifest_sha256}}
