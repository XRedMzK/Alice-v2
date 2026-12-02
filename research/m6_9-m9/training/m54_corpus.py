"""M5.4 explicit virtual continuation order over immutable old/new CLM shards.

The consumed100M M5.3 prefix and complete pending B8 batch13335 are unchanged.
After window106687, OLD8/NEW8/NEW8 exposes expanded data without repeating
supervised positions. The order migration is explicit, not an old-plan Resume.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from training.m51_corpus import M51Corpus
from training.m53_corpus import M53Corpus
from training.m50_corpus import TOKENIZER_SHA256
ROOT=Path(__file__).resolve().parents[1]
KIND='alice.m54.virtual-continuation-corpus.v1'
OLD_SHA='d8c2d26c0bd75cb7e7418ed60d720487e8fd1f1a32bb33a500940cf0709954ab'
DEFAULT_ROOT=ROOT/'data/m5_4/corpus-v2-qualified'


def sha(path):
    with Path(path).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()


class M54Corpus:
    def __init__(self,root=DEFAULT_ROOT,split='train',sequence_length=1024,seed=5150,window_limit=None,allow_closed_test=False):
        root=Path(root);self.manifest_path=root/'manifest.json' if root.is_dir() else root;self.root=self.manifest_path.parent.resolve();self.manifest=json.loads(self.manifest_path.read_text());self.manifest_sha256=sha(self.manifest_path)
        m=self.manifest
        if m.get('kind')!=KIND or m['tokenizer_sha256']!=TOKENIZER_SHA256 or m['old_manifest_sha256']!=OLD_SHA:raise ValueError('Frozen virtual corpus identity differs')
        if m.get('qualification',{}).get('status')!='passed':raise ValueError('Virtual corpus requires completed independent CPU qualification')
        if split not in ('train','validation','test'):raise ValueError('Unknown virtual corpus split')
        if split=='test' and not allow_closed_test:raise PermissionError('M54 new closed test requires explicit final authorization')
        if seed!=5150 or sequence_length!=1024:raise ValueError('M54 continuation requires frozen data seed5150/T1024')
        if split=='train' and window_limit is not None:raise ValueError('Do not truncate/reindex the global continuation stream; limit updates instead')
        old=(ROOT/m['old_manifest']['path']).resolve();ext=(self.root/m['extension_manifest']['path']).resolve()
        if not old.is_relative_to(ROOT) or sha(old)!=OLD_SHA or not ext.is_relative_to(self.root) or sha(ext)!=m['extension_manifest']['sha256']:raise ValueError('Old/extension manifest bytes differ')
        self.split=split;self.sequence_length=sequence_length;self.seed=seed;self.corpus_source_sha256=sha(Path(__file__));self.tokenizer_sha256=TOKENIZER_SHA256
        self.segments={1:M51Corpus(ext,split=split,sequence_length=1024,seed=5150,window_limit=window_limit,allow_closed_test=allow_closed_test)}
        if split=='train':
            self.segments[0]=M53Corpus(old,split='train',sequence_length=1024,seed=5150)
            ref=m['virtual_train_index'];path=(self.root/ref['path']).resolve()
            if not path.is_relative_to(self.root) or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Frozen virtual index differs')
            if ref['columns']!=['origin_segment','source_window_index','target_count']:raise ValueError('Unknown virtual index layout')
            self.windows=np.memmap(path,mode='r',dtype='<i8',shape=(ref['count'],3));self._count=len(self.windows)
            if int(self.windows[:,2].sum())!=m['total_train_targets']:raise ValueError('Virtual stream capacity differs')
        else:self.windows=self.segments[1].windows;self._count=len(self.segments[1])
        self.tokenizer=self.segments[1].tokenizer
        self.info={'split':split,'windows':self._count,'sequence_length':1024,'seed':5150,'manifest_sha256':self.manifest_sha256,'tokenizer_sha256':TOKENIZER_SHA256,
            'old_manifest_sha256':OLD_SHA,'total_actual_targets':m['total_train_targets'] if split=='train' else self.segments[1].info['total_actual_targets'],'finite_nonrepeating':True,
            'window_order':'Preserved M53 consumed100M/fullB8 batch13335 then OLD8/NEW8/NEW8 without replacement' if split=='train' else 'New extension heldout only; document-local frozen order',
            'virtual_index_columns':['origin_segment','source_window_index','target_count'] if split=='train' else ['doc_no','input_start','target_count']}

    def __len__(self):return self._count

    def window(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError('Virtual window outside finite corpus')
        if self.split=='train':
            segment,source_index,n=map(int,self.windows[index]);row=self.segments[segment].window(source_index)
            if row['meta']['target_count']!=n:raise ValueError('Virtual source window target count differs')
        else:row=self.segments[1].window(index)
        row['meta']['window_index']=index
        return row

    def target_count_in_batch(self,batch_index,microbatch_size):
        if type(batch_index) is not int or batch_index<0 or type(microbatch_size) is not int or microbatch_size<1:raise ValueError('Invalid virtual batch cursor')
        begin=batch_index*microbatch_size
        if begin>=len(self):raise StopIteration('Finite unique continuation data exhausted; no epochs')
        return int(self.windows[begin:min(begin+microbatch_size,len(self)),2].sum())

    def batch(self,batch_index,microbatch_size):
        self.target_count_in_batch(batch_index,microbatch_size);rows=[]
        for i in range(microbatch_size):
            index=batch_index*microbatch_size+i
            if index<len(self):rows.append(self.window(index))
            else:rows.append({'input_ids':torch.zeros(1024,dtype=torch.long),'targets':torch.full((1024,),-100,dtype=torch.long),'target_bytes':torch.zeros(1024,dtype=torch.long),'meta':{'doc_id':None,'domain':None,'target_count':0,'raw_target_bytes':0,'true_length':0,'padding_row':True}})
        x=torch.stack([r['input_ids'] for r in rows]);y=torch.stack([r['targets'] for r in rows]);b=torch.stack([r['target_bytes'] for r in rows])
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':{'rows':[r['meta'] for r in rows],'batch_index':batch_index,'supervised_tokens':int(y.ne(-100).sum()),'processed_positions':x.numel(),'actual_input_tokens':sum(r['meta']['true_length'] for r in rows),'target_raw_bytes':int(b.sum()),'manifest_sha256':self.manifest_sha256,'seed':5150,'finite_nonrepeating':True}}
