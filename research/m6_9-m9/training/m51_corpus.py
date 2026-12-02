"""Finite M5.1 document-local CLM stream over read-only memory-mapped shards.

No epochs, corpus cycling, cross-document packing, or whole-corpus token array
is created. The frozen window permutation is shared by both model families.
"""
from __future__ import annotations
from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch
from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER,TOKENIZER_SHA256

VERSION='alice.m51.streaming-authentic-clm.v1'
DOMAINS=('ru','en','code')
DEFAULT_ROOT=Path(__file__).resolve().parents[1]/'data/m5_1/corpus-v1'


def sha(path):
    with Path(path).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()


class M51Corpus:
    def __init__(self,root=DEFAULT_ROOT,split='train',sequence_length=1024,seed=5150,window_limit=None,allow_closed_test=False):
        if split not in ('train','validation','test'):raise ValueError('Unknown corpus split')
        if split=='test' and not allow_closed_test:raise PermissionError('Closed test requires explicit final-evaluation authorization')
        if type(sequence_length) is not int or sequence_length<2:raise ValueError('Invalid CLM context length')
        if window_limit is not None and (type(window_limit) is not int or window_limit<1):raise ValueError('Positive window cap required')
        root=Path(root);self.manifest_path=root/'manifest.json' if root.is_dir() else root
        self.root=self.manifest_path.parent.resolve();self.manifest=json.loads(self.manifest_path.read_text());self.manifest_sha256=sha(self.manifest_path)
        if self.manifest.get('kind')!=VERSION or self.manifest['tokenizer']['sha256']!=TOKENIZER_SHA256 or sha(TOKENIZER)!=TOKENIZER_SHA256:
            raise ValueError('Corpus/production-tokenizer identity differs')
        if seed!=self.manifest['order_seed']:raise ValueError('Corpus order seed differs from frozen finite permutation')
        self.split=split;self.sequence_length=sequence_length;self.seed=seed;self.window_limit=window_limit
        self.tokenizer=NativeTokenizer(TOKENIZER);self.tokenizer_sha256=TOKENIZER_SHA256;self.corpus_source_sha256=sha(Path(__file__))
        self._verified={};self._maps=OrderedDict();entry=self.manifest['splits'][split]
        database=self._file(entry['database']);self.connection=sqlite3.connect(f'file:{database}?mode=ro&immutable=1',uri=True);self.connection.row_factory=sqlite3.Row
        index=entry['indexes'].get(str(sequence_length))
        if index is None:raise ValueError('Requested context has no frozen nonrepeating window index')
        index_path=self._file(index);self.windows=np.memmap(index_path,mode='r',dtype='<i8',shape=(index['count'],3))
        self._count=min(len(self.windows),window_limit) if window_limit else len(self.windows)
        if not self._count:raise ValueError('Empty selected corpus windows')
        selected=self.windows[:self._count];counts={d:0 for d in DOMAINS};docs={d:set() for d in DOMAINS};targets={d:0 for d in DOMAINS}
        for no,start,n in selected:
            doc=self._doc(int(no));domain=doc['domain'];counts[domain]+=1;docs[domain].add(int(no));targets[domain]+=int(n)
        self.info={'split':split,'documents':entry['documents'],'windows':self._count,'sequence_length':sequence_length,
            'seed':seed,'window_limit':window_limit,'manifest_sha256':self.manifest_sha256,'tokenizer_sha256':TOKENIZER_SHA256,
            'selected_windows_by_domain':counts,'selected_documents_by_domain':{d:len(s) for d,s in docs.items()},
            'selected_supervised_targets_by_domain':targets,'total_actual_targets':sum(targets.values()),
            'full_split_actual_targets':entry['supervised_targets'],'finite_nonrepeating':True,
            'window_order':'seeded per-domain document permutation; document round-robin then40/40/20 without replacement',
            'token_storage':'readonly mmap uint16 token/byte shards; SQLite document metadata'}

    def __len__(self):return self._count

    def _file(self,entry):
        path=(self.root/entry['path']).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Corpus path escapes frozen root')
        stat=path.stat();stamp=(stat.st_ino,stat.st_size,stat.st_mtime_ns)
        old=self._verified.get(str(path))
        if old is not None:
            if old!=stamp:raise ValueError('Corpus source mutated after pinning')
        else:
            if stat.st_size!=entry['bytes'] or sha(path)!=entry['sha256']:raise ValueError('Corpus source digest/size differs')
            self._verified[str(path)]=stamp
        return path

    @lru_cache(maxsize=1024)
    def _doc(self,no):
        result=self.connection.execute('SELECT doc_no,doc_id,domain,group_id,source_id,token_shard,token_offset,sequence_tokens,text_utf8_bytes,text_sha256 FROM documents WHERE doc_no=?',(no,)).fetchone()
        if result is None:raise ValueError('Window references a missing/split-foreign document')
        return dict(result)

    def _shard(self,key):
        entry=self.manifest['shards'][key]
        token_path=self._file(entry['tokens']);byte_path=self._file(entry['byte_counts'])
        if key in self._maps:self._maps.move_to_end(key);return self._maps[key]
        tokens=np.memmap(token_path,mode='r',dtype='<u2',shape=(entry['sequence_tokens'],))
        byte_counts=np.memmap(byte_path,mode='r',dtype='<u2',shape=(entry['sequence_tokens'],))
        self._maps[key]=(tokens,byte_counts)
        while len(self._maps)>8:self._maps.popitem(last=False)
        return tokens,byte_counts

    def window(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError('Window outside finite corpus')
        no,start,count=map(int,self.windows[index]);doc=self._doc(no)
        if start<0 or count<1 or count>self.sequence_length or start+count>=doc['sequence_tokens']:raise ValueError('Window crosses document boundary')
        tokens,bytes_=self._shard(doc['token_shard']);offset=doc['token_offset'];base=offset+start
        x=torch.zeros(self.sequence_length,dtype=torch.long);y=torch.full_like(x,-100);b=torch.zeros_like(x)
        x[:count]=torch.from_numpy(tokens[base:base+count].astype(np.int64));y[:count]=torch.from_numpy(tokens[base+1:base+count+1].astype(np.int64))
        b[:count]=torch.from_numpy(bytes_[base+1:base+count+1].astype(np.int64))
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':{'doc_id':doc['doc_id'],'domain':doc['domain'],
            'group_id':doc['group_id'],'source_id':doc['source_id'],'target_start':start+1,'input_start':start,
            'target_count':count,'true_length':count,'raw_target_bytes':int(b.sum()),'window_index':index,
            'source_text_sha256':doc['text_sha256']}}

    def batch(self,batch_index,microbatch_size):
        if type(batch_index) is not int or batch_index<0 or type(microbatch_size) is not int or microbatch_size<1:raise ValueError('Invalid indexed batch')
        if batch_index*microbatch_size>=len(self):raise StopIteration('Finite corpus exhausted; repetition is forbidden')
        entries=[]
        for i in range(microbatch_size):
            position=batch_index*microbatch_size+i
            if position<len(self):entries.append(self.window(position))
            else:entries.append({'input_ids':torch.zeros(self.sequence_length,dtype=torch.long),
                'targets':torch.full((self.sequence_length,),-100,dtype=torch.long),'target_bytes':torch.zeros(self.sequence_length,dtype=torch.long),
                'meta':{'doc_id':None,'domain':None,'target_count':0,'raw_target_bytes':0,'true_length':0,'padding_row':True}})
        x=torch.stack([r['input_ids'] for r in entries]);y=torch.stack([r['targets'] for r in entries]);b=torch.stack([r['target_bytes'] for r in entries])
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':{'rows':[r['meta'] for r in entries],
            'batch_index':batch_index,'supervised_tokens':int(y.ne(-100).sum()),'processed_positions':int(x.numel()),
            'actual_input_tokens':sum(r['meta']['true_length'] for r in entries),'target_raw_bytes':int(b.sum()),
            'manifest_sha256':self.manifest_sha256,'seed':self.seed,'finite_nonrepeating':True}}

    def iter_documents(self):
        """Single-pass full documents for train-only count models; no duplicated boundaries."""
        query='SELECT doc_no FROM documents ORDER BY order_key,doc_id'
        for result in self.connection.execute(query):
            doc=self._doc(int(result[0]));tokens,_=self._shard(doc['token_shard']);offset=doc['token_offset']
            yield {'id':doc['doc_id'],'domain':doc['domain'],'split':self.split,
                'ids':tokens[offset:offset+doc['sequence_tokens']],'group_id':doc['group_id']}


CLMCorpus=M51Corpus
