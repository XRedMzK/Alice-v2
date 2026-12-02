"""Window-level NLL receipts and document-cluster uncertainty for M5.2.

No logits are retained. Primary selection is the predefined equal macro over
domain/position strata. Closed panels have no selection score.
"""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
import torch
from torch.nn import functional as F


def measures(nll,targets,bytes_):
    ce=nll/targets if targets else None
    return {'nll_sum':nll,'targets':targets,'bytes':bytes_,'ce':ce,
        'perplexity':math.exp(ce) if ce is not None and ce<700 else None,
        'bpb':nll/math.log(2)/bytes_ if bytes_ else None}


def evaluate_panels(model,panels,*,device,batch_size=8,selection_panels=(),check=None):
    device=torch.device(device);previous=model.training;model.eval();results={};records=[]
    try:
        with torch.no_grad():
            for name,data in panels.panels.items():
                nll_sum=0.;targets=bytes_=eos=0
                for start in range(0,len(data),batch_size):
                    if check:check()
                    rows=[data.window(i) for i in range(start,min(start+batch_size,len(data)))]
                    x=torch.stack([r['input_ids'] for r in rows]).to(device);y=torch.stack([r['targets'] for r in rows]).to(device)
                    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                        logits=model(x);values=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),y.reshape(-1),
                            reduction='none',ignore_index=-100).reshape(y.shape)
                    values=values.double().cpu()
                    for i,row in enumerate(rows):
                        meta=row['meta'];n=int(row['targets'].ne(-100).sum());b=int(row['target_bytes'].sum());loss=float(values[i].sum())
                        if not math.isfinite(loss):raise FloatingPointError('Nonfinite held-out NLL')
                        nll_sum+=loss;targets+=n;bytes_+=b;eos+=int(row['targets'].eq(2).sum())
                        records.append({'panel':name,'doc_id':meta['doc_id'],'group_id':meta.get('group_id',meta['doc_id']),
                            'domain':meta['domain'],'position':meta.get('panel_position',meta.get('position',name.rsplit('_',1)[-1])),
                            'input_start':meta.get('input_start'),'target_start':meta.get('target_start'),
                            **measures(loss,n,b)})
                    del logits,values,x,y
                results[name]={'total':{**measures(nll_sum,targets,bytes_),'eos':eos,'windows':len(data)},
                    'info':data.info,'manifest_sha256':panels.manifest_sha256}
    finally:model.train(previous)
    if any(name not in results for name in selection_panels):raise ValueError('Missing a predefined selection stratum')
    primary=sum(results[n]['total']['ce'] for n in selection_panels)/len(selection_panels) if selection_panels else None
    return {'primary_ce':primary,'primary_scope':'Equal macro over predeclared domain×position ID strata only; OOD separate',
        'selection_panels':list(selection_panels),'panels':results,'window_records':records,
        'panel_manifest_sha256':panels.manifest_sha256,'retained_logits':False}


def paired_cluster(left,right,selection_panels,*,seed=5252,resamples=2000):
    """Paired, domain-stratified document resampling retains all positions."""
    def index(rows):
        result={}
        for row in rows:
            if row['panel'] not in selection_panels:continue
            key=(row['panel'],row['doc_id'],row['target_start'])
            if key in result:raise ValueError('Duplicate held-out window')
            result[key]=row
        return result
    a,b=index(left),index(right)
    if not a or set(a)!=set(b):raise ValueError('Paired windows differ')
    documents=defaultdict(lambda:defaultdict(list))
    for key,x in a.items():
        y=b[key]
        if (x['domain'],x['targets'],x['bytes'],x['group_id'])!=(y['domain'],y['targets'],y['bytes'],y['group_id']):
            raise ValueError('Paired domain/label/byte/group identities differ')
        documents[x['domain']][x['doc_id']].append((x['panel'],x['nll_sum']-y['nll_sum'],x['targets']))
    def score(chosen):
        totals=defaultdict(lambda:[0.,0])
        for rows in chosen:
            for panel,delta,n in rows:totals[panel][0]+=delta;totals[panel][1]+=n
        if set(totals)!=set(selection_panels):raise ValueError('Resample lost a primary stratum')
        return sum(totals[p][0]/totals[p][1] for p in selection_panels)/len(selection_panels)
    point=score([rows for domain in documents.values() for rows in domain.values()]);rng=np.random.default_rng(seed);draws=[]
    for _ in range(resamples):
        chosen=[]
        for domain in sorted(documents):
            values=[documents[domain][doc] for doc in sorted(documents[domain])]
            chosen.extend(values[int(i)] for i in rng.integers(0,len(values),len(values)))
        draws.append(score(chosen))
    lower,upper=np.quantile(draws,[.025,.975])
    return {'paired_macro_CE_left_minus_right':point,'CI95':[float(lower),float(upper)],'seed':seed,'resamples':resamples,
        'documents_by_domain':{d:len(v) for d,v in documents.items()},'windows':len(a),
        'method':'Paired domain-stratified document clusters, all positions retained together',
        'scope':'Panel document sampling uncertainty only; not training-seed uncertainty. Documents within one source subsystem can remain correlated.'}
