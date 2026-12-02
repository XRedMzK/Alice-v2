"""CPU-only train-frequency tokenizer/length audit and independent privacy QA.

Closed-test text is not opened. Test byte/token frequencies and document lengths
are metadata from the preparation stage, never model-selection measurements.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
import zlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER,token_byte_lengths
from training.m51_corpus import sha

EMAIL=re.compile(r"(?u)(?<!\w)[\w.!#$%&'*+/=?^_`{|}~-]+@[\w-]+(?:\.[\w-]+)+")
PHONE=re.compile(r'(?i)(?:\b(?:phone|telephone|телефон)\s*[:=]?\s*[+()\d][\d ()\t.-]{6,}\d|\+\d[\d ()\t.-]{8,18}\d)')
ID=re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
SECRET=re.compile(r'(?:-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,})')


def weighted_quantiles(hist):
    total=sum(hist.values())
    if not total:return None
    cumulative=0;out={};wanted=[('min',0.),('p05',.05),('median',.5),('p95',.95),('p99',.99),('max',1.)]
    for value,count in sorted(hist.items()):
        cumulative+=count
        for name,q in wanted:
            if name not in out and cumulative>=max(1,q*total):out[name]=value
    return out


def audit(root):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text());tokenizer=NativeTokenizer(TOKENIZER);byte_lengths=token_byte_lengths(tokenizer)
    freq_ref=manifest['frequencies'];freq_path=root/freq_ref['path']
    if sha(freq_path)!=freq_ref['sha256']:raise ValueError('Frequency snapshot digest differs')
    with np.load(freq_path,allow_pickle=False) as f:freq=f['counts']
    if freq.shape!=(3,3,32768) or freq[:,:,:7].any():raise ValueError('Frequency denominator includes protocol IDs')
    train=freq[0].sum(axis=0);rare=train<=5;unseen=train==0
    broken=np.array(['\ufffd' in tokenizer.decode([i]) for i in range(32768)],dtype=bool);broken[:7]=False
    output={};privacy=Counter();hits=[];accepted_old_groups=set();old=json.loads((ROOT/'data/m5_0/corpus-v1/manifest.json').read_text())
    old_ids=defaultdict(set)
    for d in old['documents']:
        if d['domain'] in ('en','ru'):old_ids[d['domain']].add(int(d['id'].split('-')[2]))
    exclusion=root/'qualification/exclusions_metadata.json'
    if exclusion.exists():
        metadata=json.loads(exclusion.read_text());accepted_old_groups={'wikidata:'+q for q in metadata['qids']}
        seeded=metadata['seeded_previous_documents'];mapped_old=metadata['mapped'];missing_old=metadata['missing']
    else:
        meta=sqlite3.connect(f'file:{root/"closed_test/preparation_dedup.sqlite"}?mode=ro',uri=True)
        mapped_old=0;missing_old=[]
        for language,ids in old_ids.items():
            for page in ids:
                row=meta.execute('SELECT qid FROM page_qid WHERE language=? AND page_id=?',(language,page)).fetchone()
                if row:accepted_old_groups.add('wikidata:'+row[0]);mapped_old+=1
                else:missing_old.append({'language':language,'page_id':page})
        seeded=meta.execute("SELECT COUNT(*) FROM seen WHERE doc_id LIKE 'M50:%'").fetchone()[0];meta.close()
    for si,split in enumerate(('train','validation','test')):
        database=root/manifest['splits'][split]['database']['path'];db=sqlite3.connect(f'file:{database}?mode=ro',uri=True);output[split]={}
        for di,domain in enumerate(('ru','en','code')):
            lengths=[int(x[0])-2 for x in db.execute('SELECT sequence_tokens FROM documents WHERE domain=?',(domain,))]
            counts=freq[si,di];total=int(counts.sum());hist=Counter()
            for token in np.flatnonzero(counts):hist[int(byte_lengths[token])]+=int(counts[token])
            value={'literal_occurrences':total,'vocabulary_types_observed':int(np.count_nonzero(counts)),
                'exact_UTF8_bytes':sum(k*v for k,v in hist.items()),'bytes_per_token':sum(k*v for k,v in hist.items())/total if total else None,
                'rare_global_train_count_le5_occurrences':int(counts[rare].sum()),'rare_global_train_count_le5_fraction':float(counts[rare].sum()/total) if total else None,
                'unseen_global_train_count0_occurrences':int(counts[unseen].sum()),'unseen_global_train_count0_fraction':float(counts[unseen].sum()/total) if total else None,
                'partial_UTF8_piece_occurrences':int(counts[broken].sum()),'partial_UTF8_piece_fraction':float(counts[broken].sum()/total) if total else None,
                'token_piece_byte_length_histogram':{str(k):v for k,v in sorted(hist.items())},
                'token_piece_byte_length_quantiles':weighted_quantiles(hist),
                'document_literal_token_length_quantiles':dict(zip(('min','p05','median','p95','max'),map(float,np.quantile(lengths,[0,.05,.5,.95,1])))) if lengths else None,
                'documents':len(lengths)}
            expected=manifest['statistics'][split][domain]
            if total!=expected.get('literal_tokens',0) or value['exact_UTF8_bytes']!=expected.get('utf8_bytes',0):raise ValueError('Independent byte/frequency totals differ')
            output[split][domain]=value
        for group, in db.execute('SELECT DISTINCT group_id FROM documents'):
            if group in accepted_old_groups:raise ValueError('A previous M50 Wikidata topic leaked into expanded corpus')
        if split!='test':
            for doc_id,compressed in db.execute('SELECT doc_id,text FROM documents'):
                text=zlib.decompress(compressed).decode('utf-8');privacy['documents_scanned']+=1
                reasons=[name for name,p in (('unicode_email',EMAIL),('obvious_phone',PHONE),('private_key_or_access_token',SECRET),('national_identifier',ID)) if p.search(text)]
                if reasons:
                    privacy['flagged_documents']+=1
                    hits.append({'doc_id_sha256':hashlib.sha256(doc_id.encode()).hexdigest(),'reasons':reasons})
        db.close()
    return {'passed':not hits,'manifest_sha256':sha(root/'manifest.json'),'predeclared_rare_threshold':5,
        'rare_frequencies_source':'train only, RU+EN+code combined; protocol IDs excluded',
        'statistics':output,'privacy_qa':dict(privacy),'privacy_findings_without_matched_values':hits,
        'closed_test_text_opened':False,'M50_exclusion':{'old_manifest_sha256':sha(ROOT/'data/m5_0/corpus-v1/manifest.json'),
            'seeded_previous_documents':seeded,'previous_wiki_documents_requested':sum(len(v) for v in old_ids.values()),'previous_wiki_documents_mapped':mapped_old,'previous_wiki_unmapped':missing_old,'excluded_previous_wikidata_groups':len(accepted_old_groups),'intersection_accepted_groups':0},
        'source_preparation_privacy_rejections':{k:v for k,v in manifest['rejections'].items() if k in ('likely_biography','obvious_email','obvious_phone','credential_pattern','identifier_pattern')},
        'scope':'Tokenizer/data QA only. No model or GPU; finite empirical privacy screening, not proof of complete absence of personal data.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'data/m5_1/corpus-v1');p.add_argument('--output',type=Path);a=p.parse_args()
    result=audit(a.root);target=a.output or a.root/'tokenizer_privacy_qa.json'
    if target.exists():raise FileExistsError('Immutable tokenizer/privacy receipt already exists')
    target.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(json.dumps({'passed':result['passed'],'privacy_qa':result['privacy_qa'],'M50_exclusion':result['M50_exclusion']}))
    if not result['passed']:raise SystemExit('Privacy QA flagged documents; do not train before review')

if __name__=='__main__':main()
