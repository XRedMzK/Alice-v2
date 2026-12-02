"""Read-only selected-file LLVM license audit with retained exact public notices.

The builder's Apache2+LLVM label is a component default; explicit per-file
SPDX and third-party permissive notices take precedence in this sidecar.
No training text, tokens, split assignments or main manifest are changed.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.m51_corpus import sha


def legal_blocks(text):
    result=[]
    pattern=re.compile(r'/\*.*?\*/|(?://[^\n]*(?:\n|$))+',re.S)
    for block in pattern.findall(text):
        if re.search(r'(?i)(copyright|SPDX-License|permission is hereby|redistribution and use|Unicode, Inc|public domain|Creative Commons|license agreement|part of the llvm project|llvm.org/LICENSE|university of illinois|NCSA)',block):result.append(block)
    return result


def classification(text,blocks):
    spdx=sorted(set(re.findall(r'SPDX-License-Identifier:\s*([^\n*]+)','\n'.join(blocks))))
    spdx=[x.strip() for x in spdx]
    notice='\n'.join(blocks);low=notice.lower()
    if spdx:return {'license':' OR '.join(spdx),'basis':'explicit file SPDX','component_default_exception':spdx!=['Apache-2.0 WITH LLVM-exception']}
    if 'unicode, inc' in low or ('unicode' in low and 'permission is hereby' in low):
        return {'license':'Unicode permissive notice (exact text retained)','basis':'file-specific permission notice','component_default_exception':True}
    if 'redistribution and use in source and binary forms' in low:
        return {'license':'BSD-style permissive notice (exact text retained)','basis':'file-specific redistribution permission','component_default_exception':True}
    if 'public domain' in low:
        return {'license':'Public-domain statement (exact text retained)','basis':'file-specific statement','component_default_exception':True}
    if 'permission is hereby granted, free of charge' in low:
        return {'license':'MIT-style permissive notice (exact text retained)','basis':'file-specific permission','component_default_exception':True}
    if 'university of illinois' in low or 'ncsa' in low:
        return {'license':'NCSA (legacy LLVM; exact header and full component license retained)','basis':'explicit UniversityIllinois/NCSA legacy header','component_default_exception':True}
    if 'part of the llvm project' in low:
        return {'license':'Apache-2.0 WITH LLVM-exception (component default; full notices retained)','basis':'LLVM project header/component LICENSE','component_default_exception':False}
    return {'license':'Component default pending ancestor-license review','basis':'No explicit file license marker; consult retained ancestor licenses','component_default_exception':True,'requires_review':True}


def audit(root,sources,output):
    root=Path(root);sources=Path(sources);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((root/'manifest.json').read_text());selected={}
    for split,entry in manifest['splits'].items():
        db=sqlite3.connect(f'file:{root/entry["database"]["path"]}?mode=ro',uri=True)
        for doc_id,title,meta in db.execute("SELECT doc_id,title,metadata_json FROM documents WHERE domain='code'"):
            selected[title]={'doc_id':doc_id,'split':split,'builder_component_label':json.loads(meta)['license']}
        db.close()
    archive=next(sources.glob('llvm-*.tar.gz'));source_plan=json.loads((sources/'source_plan.json').read_text());revision=source_plan['llvm_commit']
    files={};ancestors={};kinds=Counter();review=[]
    with tarfile.open(archive,'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():continue
            path='/'.join(entry.name.split('/')[1:]);base=path.rsplit('/',1)[-1].upper()
            is_license=base.startswith(('LICENSE','COPYING','NOTICE','COPYRIGHT')) and entry.size<=1_000_000
            if path not in selected and not is_license:continue
            raw=tar.extractfile(entry).read()
            if is_license:
                parent=path.rsplit('/',1)[0] if '/' in path else ''
                if any(p.startswith(parent+'/') for p in selected):ancestors[path]=raw
            if path in selected:
                text=raw.decode('utf-8');blocks=legal_blocks(text);kind=classification(text,blocks);kinds[kind['license']]+=1
                files[path]={**selected[path],**kind,'raw_source_sha256':hashlib.sha256(raw).hexdigest(),
                    'source_url':f'https://github.com/llvm/llvm-project/blob/{revision}/{path}',
                    'public_required_notices':blocks,'notices_sha256':hashlib.sha256('\n'.join(blocks).encode()).hexdigest()}
                if kind.get('requires_review'):review.append(path)
    if set(files)!=set(selected):raise ValueError('A selected code path is missing from pinned source archive')
    license_refs={}
    (output/'licenses').mkdir()
    for path,raw in sorted(ancestors.items()):
        name=hashlib.sha256(path.encode()).hexdigest()[:20]+'.txt';target=output/'licenses'/name;target.write_bytes(raw)
        license_refs[path]={'path':'licenses/'+name,'sha256':sha(target),'source_url':f'https://github.com/llvm/llvm-project/blob/{revision}/{path}'}
    for path,entry in files.items():
        applicable=[name for name in ancestors if path.startswith(name.rsplit('/',1)[0]+'/')]
        entry['applicable_ancestor_licenses']={name:license_refs[name] for name in sorted(applicable)}
        if not applicable:raise ValueError('Selected code has no retained parent component license')
    with (output/'selected_file_notices.jsonl').open('w') as h:
        for path,entry in sorted(files.items()):h.write(json.dumps({'source_path':path,**entry},ensure_ascii=False)+'\n')
    result={'main_manifest_sha256':sha(root/'manifest.json'),'llvm_commit':revision,'archive_sha256':sha(archive),
        'selected_files':len(files),'license_classification_counts':dict(kinds),'component_default_exceptions':sum(x['component_default_exception'] for x in files.values()),
        'requires_manual_ancestor_review':review,'ancestor_licenses':license_refs,'selected_notices_sha256':sha(output/'selected_file_notices.jsonl'),
        'metadata_policy':'Explicit per-file SPDX/notices and retained nearest ancestor licenses override the builder generic component label. This read-only sidecar corrects provenance descriptions; it does not relicense files.',
        'training_text_changed':False,'closed_test_token_text_opened':False,'public_source_license_headers_audited_for_test_files':True}
    (output/'summary.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('selected_files','license_classification_counts','component_default_exceptions','requires_manual_ancestor_review')}))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'data/m5_1/corpus-v1');p.add_argument('--sources',type=Path,default=ROOT/'data/m5_1/sources-v1');p.add_argument('--output',type=Path,default=ROOT/'data/m5_1/code-license-audit-v1');a=p.parse_args();audit(a.root,a.sources,a.output)

if __name__=='__main__':main()
