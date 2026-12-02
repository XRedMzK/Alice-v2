"""M5.6 validation-only metrics and paired document-cluster uncertainty.

Numerical forward/bucket definitions are reused unchanged from M5.5.  M5.6
never opens a closed test.  Gold only labels diagnostics after forward NLL.
"""
from __future__ import annotations
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
from training.m50_corpus import TOKENIZER_SHA256
from training.m52_panels import PanelDataset
from training.m54_evaluation import ValidationPanels
from training.m55_evaluation import (sha, local_buckets, compact_result,
                                     evaluate_panels as _evaluate_panels)

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 5156
PRIMARY = [f'id_{d}_{p}' for d in ('ru','en','code') for p in ('start','middle','end')]


class Panels(ValidationPanels):
    def __init__(self, path, *, split='validation', **kwargs):
        if split != 'validation' or kwargs:
            raise PermissionError('M5.6 uses frozen validation only; no closed/test access')
        super().__init__(path)
        self.closed_authorization = None


def evaluate_panels(model, panels, *, device, batch_size=8, check=None):
    if panels.split not in ('validation','train_gap'):
        raise PermissionError('M5.6 evaluation cannot open test panels')
    result = _evaluate_panels(model, panels, device=device, batch_size=batch_size, check=check)
    result.update(kind='alice.m56.train-gap-readout.v1' if panels.split=='train_gap' else 'alice.m56.validation-readout.v1',
                  stage='M5.6', closed_test_opened=False, closed_authorization=None,
                  evaluation_source_sha256=sha(__file__), reused_metric_source_sha256=sha(ROOT/'training/m55_evaluation.py'))
    return result


def evaluate_training_validation(model, panel_manifest, *, device, batch_size=8, check=None):
    return evaluate_panels(model, Panels(panel_manifest), device=device, batch_size=batch_size, check=check)


class TrainGapPanels:
    def __init__(self,path,*,expected_cohort_sha256):
        path=Path(path);self.manifest_path=path/'manifest.json' if path.is_dir() else path
        self.root=self.manifest_path.parent.resolve();self.manifest=json.loads(self.manifest_path.read_text())
        self.manifest_sha256=sha(self.manifest_path);m=self.manifest
        names=[f'train_gap_{d}' for d in ('ru','en','code')]
        if (m.get('kind')!='alice.m56.fixed-train-gap-panels.v1' or m.get('sequence_length')!=1024
            or m.get('tokenizer_sha256')!=TOKENIZER_SHA256 or m.get('cohort_manifest_sha256')!=expected_cohort_sha256
            or set(m.get('selection_panels',[]))!=set(names) or set(m.get('panels',{}))!=set(names)):
            raise ValueError('Frozen shared M5.6 train-gap identity differs')
        self.panels={}
        for name,entry in m['panels'].items():
            if entry['split']!='train':raise PermissionError('Held-out/closed material cannot become train-gap')
            data=PanelDataset(self.root,name,entry,m,self.manifest_sha256)
            if (len(data)!=16 or not (data.y!=-100).all() or np.any(data.y[:,:-1]!=data.x[:,1:])
                or np.any((data.x<0)|(data.x>=32768)) or np.any(~((data.y==2)|((data.y>=7)&(data.y<32768))))
                or np.any(data.b<0) or np.any(data.b[data.y==2]!=0)):
                raise ValueError('Train-gap requires full-supervised causal16 windows per domain')
            self.panels[name]=data
        self.split='train_gap';self.closed_authorization=None
        self.info={'split':'train_gap','selection_panels':[],'closed_test_opened':False}


def evaluate_train_gap(model,path,validation,*,expected_cohort_sha256,model_identity,device,batch_size=8,check=None):
    panels=TrainGapPanels(path,expected_cohort_sha256=expected_cohort_sha256)
    value=evaluate_panels(model,panels,device=device,batch_size=batch_size,check=check)
    value['validation_minus_train_macro_CE']=validation['primary_ce']-value['descriptive_primary_macro_ce']
    value['gap_scope']='Shared48 cohort train windows (16/domain) versus144 validation primary windows; different documents/position sampling. Descriptive gap, not an unbiased generalization estimator. Original and within-M56 exposure statuses are kept separate.'
    order=model_identity.get('data_order');new_targets=model_identity.get('M56_new_targets')
    exposure={'order':order,'new_targets':new_targets,'rows':[],'status_scope':'Metadata exposure of these fixed train windows; no gold enters generation or selection.'}
    for data in panels.panels.values():
        for meta in data.rows:
            end=meta.get('m56_exposure_end_targets',{}).get(order) if order else None
            span=meta.get('m56_exposure_target_ranges',{}).get(order) if order else None
            coverage=(max(0,min(new_targets,span['end'])-span['start']) if span and new_targets is not None else 0 if new_targets==0 else None)
            exposure['rows'].append({'doc_id':meta['doc_id'],'source_example_id':meta.get('source_example_id',meta.get('selected_example_id')),
                'original_exposure_at_A400':meta.get('original_exposure_at_A400'),
                'M56_supervised_by_checkpoint':bool(new_targets>=end) if end is not None and new_targets is not None else False if new_targets==0 else None,
                'M56_exposure_end_targets':end,'M56_actual_supervised_targets_in_window':coverage,
                'M56_window_supervised_targets':span['end']-span['start'] if span else 1024,
                'M56_coverage_scope':'Full/partial/newly-unseen labels in this M56 order only; original source exposure is a separate field'})
    if model_identity.get('targets')==501872537 and model_identity.get('checkpoint_kind')=='m55.resume_full.v1':
        exposure['historical_scope']='Historical A501M exhausted every original M54 train position once; these cohort train rows were already supervised in that separate lineage. No M56 order/phase is assigned.'
    known=[r['M56_actual_supervised_targets_in_window'] for r in exposure['rows']]
    exposure['M56_covered_labels_total']=sum(known) if all(v is not None for v in known) else None
    exposure['original_seen_windows_at_A400']=sum(bool(r['original_exposure_at_A400']) for r in exposure['rows'])
    exposure['M56_fully_supervised_windows']=sum(r['M56_supervised_by_checkpoint'] is True for r in exposure['rows']) if new_targets is not None else None
    value['exposure']=exposure
    return value



from training.m56_uncertainty import paired_document_bootstrap
