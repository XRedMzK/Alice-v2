"""CPU-only M5.6 paired document-cluster bootstrap over observed JSON records."""
from collections import defaultdict
import math
import numpy as np
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 5156
PRIMARY = [f'id_{d}_{p}' for d in ('ru','en','code') for p in ('start','middle','end')]

def _records(value,role):
    if value.get('split') not in ('validation','train_gap') or value.get('closed_test_opened') is not False:
        raise PermissionError('Uncertainty accepts existing validation/train JSON only, never test')
    records=value.get('window_records',[])
    if not records:raise ValueError('Per-document window records required for clustered uncertainty')
    result={}
    for row in records:
        key=(role,row['panel'],str(row['doc_id']),row.get('input_start'),row.get('target_start'))
        if key in result:raise ValueError('Duplicate window record')
        if row['domain'] not in ('ru','en','code') or row['targets']<=0 or not math.isfinite(row['nll_sum']):
            raise ValueError('Invalid observed window')
        for bucket in ('valid','novel_4gram','repeated_4gram'):
            item=row['diagnostics'][bucket]
            if (item['targets']<0 or item['bytes']<0 or not math.isfinite(item['nll_sum']) or item['nll_sum']<0):
                raise ValueError('Invalid diagnostic measure')
        if (row['bytes']<0 or row['nll_sum']<0 or row['diagnostics']['valid']['targets']!=row['targets']
            or row['diagnostics']['valid']['bytes']!=row['bytes']
            or not math.isclose(row['diagnostics']['valid']['nll_sum'],row['nll_sum'],rel_tol=1e-10,abs_tol=1e-8)):
            raise ValueError('Window valid measure differs from diagnostics')
        result[key]=row
    return result


def paired_document_bootstrap(left,right,*,train_left=None,train_right=None,
                              replicates=BOOTSTRAP_REPLICATES,seed=BOOTSTRAP_SEED):
    """Same cluster multiplicities on each side; all positions stay together.

    Resample documents within each role/domain, not individual windows.  When a
    document appears in primary and supplemental panels, its same multiplicity
    applies to every appearance. Invalid zero-denominator metric replicates are
    counted and omitted for that metric; no redraw hides missing information.
    """
    if type(replicates) is not int or not 1<=replicates<=10000:raise ValueError('Bounded bootstrap replicates required')
    if (train_left is None)!=(train_right is None):raise ValueError('Paired train-gap inputs required')
    a=_records(left,'validation');b=_records(right,'validation')
    if train_left is not None:a.update(_records(train_left,'train_gap'));b.update(_records(train_right,'train_gap'))
    if set(a)!=set(b):raise ValueError('Paired windows/document identities differ')
    keys=sorted(a);rows_a=[a[k] for k in keys];rows_b=[b[k] for k in keys]
    for x,y in zip(rows_a,rows_b):
        if any(x[k]!=y[k] for k in ('domain','targets','bytes')):raise ValueError('Paired fixed denominators differ')
        for bucket in ('valid','novel_4gram','repeated_4gram'):
            if any(x['diagnostics'][bucket][k]!=y['diagnostics'][bucket][k] for k in ('targets','bytes')):
                raise ValueError('Paired diagnostic memberships differ')
    strata=defaultdict(list)
    for i,(key,row) in enumerate(zip(keys,rows_a)):strata[(key[0],row['domain'])].append(i)
    rng=np.random.default_rng(seed);weights=np.ones((replicates+1,len(keys)),dtype=np.float64);cluster_counts={}
    for stratum,indices in sorted(strata.items()):
        docs=sorted({str(rows_a[i]['doc_id']) for i in indices});lookup={d:j for j,d in enumerate(docs)}
        draws=rng.multinomial(len(docs),np.full(len(docs),1/len(docs)),size=replicates)
        for i in indices:weights[1:,i]=draws[:,lookup[str(rows_a[i]['doc_id'])]]
        cluster_counts['/'.join(stratum)]=len(docs)
    specs={}
    def add(name,indices,bucket=None,bpb=False):specs[name]=(indices,bucket,bpb)
    for role in ('validation','train_gap'):
        panels=sorted({r['panel'] for k,r in a.items() if k[0]==role})
        for panel in panels:
            indices=[i for i,k in enumerate(keys) if k[0]==role and rows_a[i]['panel']==panel]
            add(f'{role}/panel/{panel}/ce',indices);add(f'{role}/panel/{panel}/bpb',indices,bpb=True)
        for d in ('ru','en','code'):
            primary={f'id_{d}_{p}' for p in ('start','middle','end')} if role=='validation' else {f'train_gap_{d}'}
            indices=[i for i,k in enumerate(keys) if k[0]==role and rows_a[i]['panel'] in primary]
            if not indices:continue
            add(f'{role}/domain/{d}/ce',indices);add(f'{role}/domain/{d}/bpb',indices,bpb=True)
            for bucket in ('novel_4gram','repeated_4gram'):
                add(f'{role}/domain/{d}/{bucket}/ce',indices,bucket)
        primary=set(PRIMARY) if role=='validation' else {f'train_gap_{d}' for d in ('ru','en','code')}
        indices=[i for i,k in enumerate(keys) if k[0]==role and rows_a[i]['panel'] in primary]
        if indices:
            for bucket in ('novel_4gram','repeated_4gram'):add(f'{role}/primary/{bucket}/ce',indices,bucket)
    def observed_vectors(rows):
        metrics={}
        for name,(indices,bucket,bpb) in specs.items():
            selected=[rows[i]['diagnostics'][bucket] if bucket else rows[i] for i in indices]
            nll=np.array([r['nll_sum'] for r in selected]);den=np.array([r['bytes'] if bpb else r['targets'] for r in selected])
            numerator=weights[:,indices]@nll;denominator=weights[:,indices]@den
            values=np.full(replicates+1,np.nan);np.divide(numerator,denominator*(math.log(2) if bpb else 1),out=values,where=denominator>0)
            metrics[name]=values
        for role,names in (('validation',PRIMARY),('train_gap',[f'train_gap_{d}' for d in ('ru','en','code')])):
            present=[f'{role}/panel/{n}/ce' for n in names]
            if all(n in metrics for n in present):metrics[f'{role}/macro_ce']=np.mean([metrics[n] for n in present],axis=0)
        if 'train_gap/macro_ce' in metrics:metrics['validation_minus_train_gap']=metrics['validation/macro_ce']-metrics['train_gap/macro_ce']
        return metrics
    ma,mb=observed_vectors(rows_a),observed_vectors(rows_b);result={}
    def summarize(values):
        valid=values[1:][np.isfinite(values[1:])]
        return {'estimate':float(values[0]) if np.isfinite(values[0]) else None,'ci95_percentile':list(map(float,np.quantile(valid,[.025,.975]))) if len(valid) else None,'valid_replicates':len(valid),'undefined_replicates':replicates-len(valid)}
    for name in sorted(ma):result[name]={'left':summarize(ma[name]),'right':summarize(mb[name]),'left_minus_right':summarize(ma[name]-mb[name])}
    return {'kind':'alice.m56.paired-document-bootstrap.v1','replicates':replicates,'seed':seed,'confidence':.95,
            'difference':'left_minus_right; lower CE/BPB is better','cluster':'document ID within role/domain; all positions and overlapping supplemental appearances kept together',
            'stratum_document_counts':cluster_counts,'window_records':len(keys),'metrics':result,'closed_test_opened':False,'GPU_used':False,
            'limitations':'Finite fixed panel, one training seed/order pair; document bootstrap does not include training-seed uncertainty or all same-author/project dependence. Narrative has few source groups. Percentile CIs are descriptive, not equivalence/noninferiority tests; no metric is silently redrawn when a bootstrap denominator is zero.'}
