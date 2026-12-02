"""M5.7 validation-only ordinary text and new narrative-document readouts.

Ordinary NLL/bytes/local-prefix diagnostics reuse the fixed M5.5 definition.
Narrative targets include the real EOS after every short independent document;
no document packing, closed-test arrays, answer oracle, or generation repair.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from training.m50_corpus import TOKENIZER_SHA256
from training.m52_panels import PanelDataset
from training.m54_evaluation import ValidationPanels
from training.m55_evaluation import (sha, local_buckets, compact_result,
                                     evaluate_panels as _evaluate_panels)
from training.m53_diagnostics import measure

ROOT = Path(__file__).resolve().parents[1]


class Panels(ValidationPanels):
    def __init__(self, path, *, split='validation', **kwargs):
        if split != 'validation' or kwargs:
            raise PermissionError('M5.7 uses frozen validation only; no closed/test access')
        super().__init__(path)
        self.closed_authorization = None


def evaluate_panels(model, panels, *, device, batch_size=8, check=None):
    if panels.split != 'validation':
        raise PermissionError('M5.7 ordinary evaluation is validation only')
    result = _evaluate_panels(model, panels, device=device, batch_size=batch_size, check=check)
    result.update(kind='alice.m57.validation-readout.v1', stage='M5.7',
                  closed_test_opened=False, closed_authorization=None,
                  evaluation_source_sha256=sha(__file__),
                  reused_metric_source_sha256=sha(ROOT/'training/m55_evaluation.py'))
    return result


def evaluate_training_validation(model, panel_manifest, *, device, batch_size=8, check=None):
    return evaluate_panels(model, Panels(panel_manifest), device=device, batch_size=batch_size, check=check)


class NarrativePanels:
    def __init__(self, path, *, split='validation', **kwargs):
        if split != 'validation' or kwargs:
            raise PermissionError('Narrative evaluation cannot load a closed/test split')
        path=Path(path);self.manifest_path=path/'manifest.json' if path.is_dir() else path
        self.root=self.manifest_path.parent.resolve();self.manifest=json.loads(self.manifest_path.read_text())
        self.manifest_sha256=sha(self.manifest_path);m=self.manifest
        if (m.get('kind')!='alice.m57.narrative-dev-panels.v1' or m.get('sequence_length')!=1024
                or m.get('tokenizer_sha256')!=TOKENIZER_SHA256
                or m.get('qualification',{}).get('status')!='passed'
                or m.get('split')!='validation' or not m.get('panels')):
            raise ValueError('Qualified frozen M57 narrative-dev manifest required')
        # All split checks precede any array loader, including unexpected entries.
        if any(e.get('split')!='validation' for e in m['panels'].values()):
            raise PermissionError('Narrative manifest contains non-validation entries')
        self.panels={};seen_docs=set();groups_by_panel={}
        for name,entry in m['panels'].items():
            if entry.get('domain') not in ('ru','en'):
                raise ValueError('Narrative panels are RU/EN only')
            data=PanelDataset(self.root,name,entry,m,self.manifest_sha256)
            if len(data)==0:raise ValueError('Empty narrative panel')
            for x,y,b,row in zip(data.x,data.y,data.b,data.rows):
                valid=y!=-100;n=int(valid.sum())
                if (n<2 or n>1024 or not valid[:n].all() or valid[n:].any()
                    or x[0]!=1 or y[n-1]!=2 or np.any(y[:n-1]<7) or np.any(y[:n-1]>=32768)
                    or np.any(x[1:n]!=y[:n-1]) or np.any(x[n:]!=0)
                    or np.any(b<0) or b[n-1]!=0 or np.any(b[n:]!=0)
                    or row.get('domain')!=entry['domain'] or row.get('doc_id') in seen_docs
                    or not row.get('group_id')):
                    raise ValueError('Narrative causal alignment, unique document, EOS or right padding differs')
                seen_docs.add(row['doc_id'])
            self.panels[name]=data;groups_by_panel[name]=len({r['group_id'] for r in data.rows})
        self.split='validation';self.closed_authorization=None
        self.info={'split':'validation','closed_test_opened':False,'groups_by_panel':groups_by_panel}


def _sum(rows):
    return measure(sum(r['nll_sum'] for r in rows),sum(r['targets'] for r in rows),sum(r['bytes'] for r in rows))


def evaluate_narrative(model,path,*,device,batch_size=8,check=None):
    import torch
    from torch.nn import functional as F
    panels=path if isinstance(path,NarrativePanels) else NarrativePanels(path)
    device=torch.device(device);previous=model.training;model.eval();records=[];totals={};eos=[]
    try:
        with torch.no_grad():
            for name,data in panels.panels.items():
                panel=[]
                for start in range(0,len(data),batch_size):
                    if check:check()
                    rows=[data.window(i) for i in range(start,min(start+batch_size,len(data)))]
                    x=torch.stack([r['input_ids'] for r in rows]).to(device)
                    y=torch.stack([r['targets'] for r in rows]).to(device)
                    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                        logits=model(x)
                        losses=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y.reshape(-1),reduction='none',ignore_index=-100).reshape(y.shape)
                    nll=losses.double().cpu().numpy();prediction=logits.argmax(-1).cpu().numpy()
                    for i,row in enumerate(rows):
                        xx=row['input_ids'].numpy();yy=row['targets'].numpy();bb=row['target_bytes'].numpy()
                        buckets=local_buckets(xx,yy,bb,nll[i]);meta=row['meta'];mask=yy==2
                        rec={'panel':name,'doc_id':meta['doc_id'],'group_id':meta['group_id'],'domain':meta['domain'],
                             'input_start':meta.get('input_start',0),'target_start':meta.get('target_start',1),
                             **buckets['valid'],'diagnostics':buckets,
                             'eos_targets':int(mask.sum()),'eos_nll_sum':float(nll[i][mask].sum()),
                             'eos_argmax_correct':int((prediction[i][mask]==2).sum()),
                             'provenance_class':meta.get('provenance_class'),
                             'ancestral_exposure':meta.get('ancestral_exposure')}
                        panel.append(rec);records.append(rec);eos.append(rec)
                    del x,y,logits,losses,nll,prediction
                totals[name]={'total':{**_sum(panel),'windows':len(data)},'info':data.info}
    finally:model.train(previous)
    by_domain={d:_sum([r for r in records if r['domain']==d and r['panel'] in ('narrative_ru','narrative_en')]) for d in ('ru','en')}
    primary=[totals[n]['total']['ce'] for n in ('narrative_ru','narrative_en') if n in totals]
    if len(primary)!=2:raise ValueError('Both frozen primary narrative language panels required')
    if any(r['provenance_class']!='synthetic_verified' or r['ancestral_exposure'] not in (0,'unseen') for r in records if r['panel'] in ('narrative_ru','narrative_en')):
        raise ValueError('Primary narrative dev must be new verified synthetic groups')
    total_eos=sum(r['eos_targets'] for r in eos)
    return {'kind':'alice.m57.narrative-validation-readout.v1','stage':'M5.7','split':'validation','closed_test_opened':False,
            'primary_ce':sum(primary)/2,'primary_scope':'Equal RU/EN macro on new synthetic verified dev; inherited real-text references remain separate',
            'by_domain_primary':by_domain,'panels':totals,'window_records':records,
            'eos':{'targets':total_eos,'nll_sum':sum(r['eos_nll_sum'] for r in eos),
                   'ce':sum(r['eos_nll_sum'] for r in eos)/total_eos,
                   'argmax_correct':sum(r['eos_argmax_correct'] for r in eos)},
            'panel_manifest_sha256':panels.manifest_sha256,'optimizer_updates':0,
            'evaluation_source_sha256':sha(__file__),'documents_are_independent_rows':True}
