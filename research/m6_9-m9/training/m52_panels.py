"""Frozen M5.2 position/domain panels; closed-test access is explicit.

These are bounded evaluation datasets, never a training stream. Every selected
row is a causally shifted window of one authentic source document.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER,TOKENIZER_SHA256

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_ROOT=ROOT/'data/m5_2/panels-v1'
KIND='alice.m52.independent-panels.v1'


def sha(path):
    with Path(path).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()


class PanelDataset:
    def __init__(self,root,name,entry,manifest,manifest_sha256):
        self.root=root;self.name=name;self.entry=entry;self.manifest=manifest;self.manifest_sha256=manifest_sha256
        self.sequence_length=manifest['sequence_length'];self.tokenizer_sha256=TOKENIZER_SHA256;self.tokenizer=NativeTokenizer(TOKENIZER)
        self.corpus_source_sha256=sha(Path(__file__))
        def checked(ref):
            path=(root/ref['path']).resolve()
            if not path.is_relative_to(root) or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:raise ValueError('Frozen panel reference differs')
            return path
        with np.load(checked(entry['arrays']),allow_pickle=False) as f:
            self.x=f['input_ids'].astype(np.int64);self.y=f['targets'].astype(np.int64);self.b=f['target_bytes'].astype(np.int64)
        self.rows=[json.loads(s) for s in checked(entry['metadata']).read_text().splitlines()]
        if self.x.shape!=self.y.shape or self.x.shape!=self.b.shape or self.x.shape!=(len(self.rows),self.sequence_length):raise ValueError('Panel tensor/metadata shape differs')
        if int((self.y!=-100).sum())!=entry['targets'] or int(self.b.sum())!=entry['target_raw_bytes']:raise ValueError('Panel supervised/byte totals differ')
        self.info={k:v for k,v in entry.items() if k not in ('arrays','metadata')}
        self.info.update(panel_name=name,split=entry['split'],windows=len(self.rows),sequence_length=self.sequence_length,
            manifest_sha256=manifest_sha256,tokenizer_sha256=TOKENIZER_SHA256,total_actual_targets=entry['targets'])

    def __len__(self):return len(self.rows)

    def window(self,index):
        if type(index) is not int or not 0<=index<len(self):raise IndexError('Panel window outside frozen rows')
        return {'input_ids':torch.from_numpy(self.x[index].copy()),'targets':torch.from_numpy(self.y[index].copy()),
            'target_bytes':torch.from_numpy(self.b[index].copy()),'meta':dict(self.rows[index])}

    def batch(self,batch_index,microbatch_size):
        if type(batch_index) is not int or batch_index<0 or type(microbatch_size) is not int or microbatch_size<1:raise ValueError('Invalid panel batch')
        if batch_index*microbatch_size>=len(self):raise StopIteration('Evaluation panel exhausted; no wrap')
        rows=[]
        for i in range(microbatch_size):
            no=batch_index*microbatch_size+i
            if no<len(self):rows.append(self.window(no))
            else:rows.append({'input_ids':torch.zeros(self.sequence_length,dtype=torch.long),
                'targets':torch.full((self.sequence_length,),-100,dtype=torch.long),'target_bytes':torch.zeros(self.sequence_length,dtype=torch.long),
                'meta':{'doc_id':None,'domain':None,'target_count':0,'raw_target_bytes':0,'true_length':0,'padding_row':True}})
        x=torch.stack([r['input_ids'] for r in rows]);y=torch.stack([r['targets'] for r in rows]);b=torch.stack([r['target_bytes'] for r in rows])
        return {'input_ids':x,'targets':y,'target_bytes':b,'meta':{'rows':[r['meta'] for r in rows],
            'batch_index':batch_index,'supervised_tokens':int(y.ne(-100).sum()),'actual_input_tokens':sum(r['meta']['true_length'] for r in rows),
            'processed_positions':int(x.numel()),'target_raw_bytes':int(b.sum()),'panel_name':self.name,'manifest_sha256':self.manifest_sha256}}


class PanelSet:
    def __init__(self,root=DEFAULT_ROOT,split='validation',allow_closed_test=False,sequence_length=1024):
        root=Path(root);self.manifest_path=root/'manifest.json' if root.is_dir() else root;self.root=self.manifest_path.parent.resolve()
        self.manifest=json.loads(self.manifest_path.read_text());self.manifest_sha256=sha(self.manifest_path);self.corpus_source_sha256=sha(Path(__file__))
        if self.manifest.get('kind')!=KIND or self.manifest['tokenizer_sha256']!=TOKENIZER_SHA256 or sha(TOKENIZER)!=TOKENIZER_SHA256:raise ValueError('Panel/tokenizer identity differs')
        if sequence_length!=self.manifest['sequence_length']:raise ValueError('Panels use the predeclared1024 context; controls should use their separate panel')
        if split not in ('validation','test'):raise ValueError('Panel split must be validation or test')
        if split=='test' and not allow_closed_test:raise PermissionError('New closed test is unavailable before candidate selection')
        self.split=split;self.sequence_length=sequence_length;self.tokenizer_sha256=TOKENIZER_SHA256;self.tokenizer=NativeTokenizer(TOKENIZER)
        self.panels={name:PanelDataset(self.root,name,entry,self.manifest,self.manifest_sha256)
            for name,entry in self.manifest['panels'].items() if entry['split']==split}
        self.panes=self.panels;self.info={'split':split,'panel_names':list(self.panels),'manifest_sha256':self.manifest_sha256,
            'selection_panels':self.manifest['selection_panels'] if split=='validation' else [],'sequence_length':sequence_length}

    def dataset(self,name):
        if name not in self.panels:
            if name in self.manifest['panels'] and self.manifest['panels'][name]['split']=='test':raise PermissionError('Closed test requires explicit PanelSet(test) authorization')
            raise KeyError(name)
        return self.panels[name]

    def batch(self,panel_name,batch_index,microbatch_size=8):return self.dataset(panel_name).batch(batch_index,microbatch_size)
