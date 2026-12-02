"""Freeze M5.2 positional/shifted validation and genuinely new closed panels.

No M5.1 source, dataset, model or code is modified. Source curation may inspect
closed documents for fixed privacy/license/dedup checks; no model metrics enter
selection. Every retained target is literal published text plus document EOS.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import ast
import bz2
import hashlib
import heapq
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
import zlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER,TOKENIZER_SHA256,token_byte_lengths
from training.m52_panels import KIND,sha
from scripts.audit_m51_tokenizer import EMAIL,PHONE,SECRET,ID
from scripts.prepare_m51_corpus import features,fingerprint,plaintext,privacy_reason
from scripts.audit_m51_code_licenses import legal_blocks,classification

OLD=ROOT/'data/m5_1/corpus-v2-qualified'
INITIAL=ROOT/'data/m5_1/corpus-v1'
SEED=5200
LENGTH=1024
N=16


def dump(path,x):Path(path).write_text(json.dumps(x,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
def h(*x):return hashlib.sha256((str(SEED)+repr(x)).encode()).hexdigest()
def ref(root,path):return {'path':str(path.relative_to(root)),'bytes':path.stat().st_size,'sha256':sha(path)}
def role_for(group):return 'validation' if int(h('new-role',group)[:8],16)%2==0 else 'test'
def private_reason(text,wiki=False):
    reason=privacy_reason(text,wiki=wiki)
    if reason:return reason
    for name,p in (('unicode_email',EMAIL),('phone',PHONE),('secret',SECRET),('identifier',ID)):
        if p.search(text):return name
    if re.search('[\x00-\x08\x0b\x0c\x0e-\x1f]',text):return 'literal_control_character'
    return None


def clean_rst(text):
    out=[];skip=False
    for line in text.splitlines():
        if line.startswith('.. '):skip=True;continue
        if skip and (not line.strip() or line[:1].isspace()):continue
        skip=False
        if line[:1].isspace():continue
        if re.fullmatch(r'[-=~^#*+]{3,}',line.strip()):continue
        if line.strip().startswith(('>>>','... ')):continue
        line=re.sub(r':[a-zA-Z0-9:_-]+:`([^`]+)`',r'\1',line)
        line=line.replace('``','').replace('`','')
        if line.strip():out.append(' '.join(line.split()))
    return '\n\n'.join(out)+'\n'


def python_topic(topic):
    topic=topic.split('.')[0].removeprefix('test_')
    aliases={'cProfile':'profile','deque':'collections','defaultdict':'collections','ordered_dict':'collections',
        'codeccallbacks':'codecs','string_literals':'string','minidom':'xml','pulldom':'xml','sax':'xml',
        'sockets':'socket','sre':'re','stdlib2':'stdlib','sys_setprofile':'sys','utf8_mode':'sys',
        'pythoninfo':'sys','capi':'sys','opcache':'sys','dynamic':'types','subclassinit':'types',
        'dictcomps':'stdtypes','iter':'stdtypes','dict':'stdtypes','list':'stdtypes','set':'stdtypes',
        'tuple':'stdtypes','bytes':'stdtypes','bytearray':'stdtypes','str':'stdtypes','unicode':'stdtypes',
        'int':'stdtypes','long':'stdtypes','float':'stdtypes','complex':'stdtypes','memoryview':'stdtypes',
        'bool':'stdtypes','range':'stdtypes','dynamicclassattribute':'types'}
    topic=aliases.get(topic,topic)
    families=('asyncio','concurrent','email','http','importlib','logging','multiprocessing','pathlib','tkinter','unittest','urllib','xml','zoneinfo','tomllib','re')
    for family in families:
        if topic==family or topic.startswith(family+'-') or topic.startswith(family+'_'):return family
    return topic


def po_translations(text):
    records=[];msgid=[];msgstr=[];active=None;fuzzy=False
    def finish():
        if msgid and ''.join(msgid) and msgstr and ''.join(msgstr) and not fuzzy:records.append(''.join(msgstr))
    for line in text.splitlines()+['']:
        if not line.strip():
            finish();msgid=[];msgstr=[];active=None;fuzzy=False;continue
        if line.startswith('#,') and 'fuzzy' in line:fuzzy=True
        if line.startswith('msgid '):active=msgid;value=line[6:]
        elif line.startswith('msgstr '):active=msgstr;value=line[7:]
        elif line.startswith('"') and active is not None:value=line
        else:continue
        try:active.append(ast.literal_eval(value))
        except (SyntaxError,ValueError):active=None
    return records


class Near:
    def __init__(self,path):
        self.old=sqlite3.connect(f'file:{INITIAL/"closed_test/preparation_dedup.sqlite"}?mode=ro',uri=True)
        self.new=sqlite3.connect(path);self.new.executescript('CREATE TABLE seen(doc_id TEXT PRIMARY KEY,exact TEXT UNIQUE,sketch BLOB,text BLOB,domain TEXT);CREATE TABLE bands(band BLOB,doc_id TEXT);CREATE INDEX band_idx ON bands(band);')
    @staticmethod
    def signature(grams):return b''.join(heapq.nsmallest(64,grams))
    @staticmethod
    def bands(sketch):return [hashlib.blake2b(sketch[i:i+64],digest_size=8).digest() for i in range(0,len(sketch),64)]
    def admit(self,doc,text):
        domain=doc['domain'];digest=fingerprint(text,domain);grams=features(text,domain);sketch=self.signature(grams);bands=self.bands(sketch);cur={sketch[i:i+8] for i in range(0,len(sketch),8)}
        for db in (self.old,self.new):
            if db.execute('SELECT 1 FROM seen WHERE exact=?',(digest,)).fetchone():return False,'exact_old_or_new_duplicate'
            marks=','.join('?' for _ in bands)
            candidates=db.execute(f'SELECT DISTINCT doc_id FROM bands WHERE band IN ({marks}) LIMIT 64',bands).fetchall()
            for (key,) in candidates:
                old_sketch,compressed,kind=db.execute('SELECT sketch,text,domain FROM seen WHERE doc_id=?',(key,)).fetchone();other={old_sketch[i:i+8] for i in range(0,len(old_sketch),8)}
                if len(cur&other)/max(1,min(len(cur),len(other)))<.65:continue
                oldgrams=features(zlib.decompress(compressed).decode(),kind)
                if len(grams&oldgrams)/max(1,len(grams|oldgrams))>=.80:return False,'near_old_or_new_duplicate'
        self.new.execute('INSERT INTO seen VALUES(?,?,?,?,?)',(doc['doc_id'],digest,sketch,zlib.compress(text.encode()),domain));self.new.executemany('INSERT INTO bands VALUES(?,?)',[(b,doc['doc_id']) for b in bands]);self.new.commit();return True,None


class Builder:
    def __init__(self,root):
        self.root=Path(root);self.started=time.time()
        if self.root.exists():raise FileExistsError('Use new immutable M52 panel root')
        self.root.mkdir(parents=True);self.root.chmod(0o700);(self.root/'closed_test').mkdir();(self.root/'closed_test').chmod(0o700);(self.root/'licenses').mkdir()
        self.oldmanifest=json.loads((OLD/'manifest.json').read_text());self.tokenizer=NativeTokenizer(TOKENIZER);self.bytes=token_byte_lengths(self.tokenizer)
        self.near=Near(self.root/'curation-dedup.sqlite');self.panels={};self.docs={};self.rejected=Counter();self.oldgroups=set();self.oldids=set();self.oldtitles=set()
        for base in (INITIAL,OLD):
            m=json.loads((base/'manifest.json').read_text())
            for split,entry in m['splits'].items():
                db=sqlite3.connect(f'file:{base/entry["database"]["path"]}?mode=ro',uri=True)
                for doc_id,group,title in db.execute('SELECT doc_id,group_id,title FROM documents'):self.oldids.add(doc_id);self.oldgroups.add(group);self.oldtitles.add(title.casefold())
                db.close()
        exclusion=json.loads((OLD/'qualification/exclusions_metadata.json').read_text());self.oldgroups.update('wikidata:'+q for q in exclusion['qids'])
        previous=json.loads((ROOT/'data/m5_0/corpus-v1/manifest.json').read_text());self.old_python_modules={d['group'].removeprefix('cpython-') for d in previous['documents'] if d['domain']=='code'}
        if any(x.startswith('sre_') for x in self.old_python_modules):self.old_python_modules.add('re')
        self.db={}
        for split in ('validation','test'):
            path=self.root/('closed_test/documents.sqlite' if split=='test' else 'documents.sqlite');db=sqlite3.connect(path)
            db.execute('CREATE TABLE documents(doc_id TEXT PRIMARY KEY,domain TEXT,group_id TEXT,source_family TEXT,text BLOB,ids BLOB,byte_counts BLOB,metadata_json TEXT)');self.db[split]=(db,path)

    def budget(self):
        if time.time()-self.started>1800:raise TimeoutError('M52 CPU preparation30minute cap')
        if sum(p.stat().st_size for p in (ROOT/'data/m5_2').rglob('*') if p.is_file())>10*1024**3:raise RuntimeError('M52 data10GiB cap')

    def document(self,doc,text,split,*,check_near=True,minimum=1025):
        self.budget();reason=private_reason(text)
        if reason:self.rejected[reason]+=1;return None
        ids=self.tokenizer.encode(text)
        if len(ids)<minimum or len(ids)>131072:self.rejected['length_filter']+=1;return None
        if any(i<7 for i in ids) or self.tokenizer.decode(ids)!=text:self.rejected['BPE_or_control_filter']+=1;return None
        byte=self.bytes[np.array(ids)]
        if int(byte.sum())!=len(text.encode()):raise ValueError('Exact UTF8 piece bytes mismatch')
        if check_near:
            admitted,reason=self.near.admit(doc,text)
            if not admitted:self.rejected[reason]+=1;return None
        record={**doc,'split':split,'literal_tokens':len(ids),'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'utf8_bytes':len(text.encode())}
        seq=np.array([1,*ids,2],dtype='<u2');byte=np.array([0,*byte,0],dtype='<u2')
        self.db[split][0].execute('INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)',(doc['doc_id'],doc['domain'],doc['group_id'],doc['source_family'],zlib.compress(text.encode()),seq.tobytes(),byte.tobytes(),json.dumps(record,ensure_ascii=False)))
        self.docs[doc['doc_id']]=(seq,byte,record);return doc['doc_id']

    def panel(self,name,doc_ids,position,distribution,*,split='validation',selection=False):
        x=[];y=[];b=[];rows=[]
        for key in doc_ids:
            seq,byte,doc=self.docs[key];targets=len(seq)-1
            start=0 if position=='start' else max(0,targets-LENGTH) if position=='end' else max(0,(targets-LENGTH)//2)
            count=min(LENGTH,targets-start);a=np.zeros(LENGTH,dtype='<u2');c=np.full(LENGTH,-100,dtype='<i4');d=np.zeros(LENGTH,dtype='<u2');a[:count]=seq[start:start+count];c[:count]=seq[start+1:start+count+1];d[:count]=byte[start+1:start+count+1]
            row={'doc_id':key,'group_id':doc['group_id'],'domain':doc['domain'],'source_family':doc['source_family'],'panel_name':name,'panel_position':position,
                'target_start':start+1,'input_start':start,'target_count':count,'true_length':count,'raw_target_bytes':int(d.sum()),'document_literal_tokens':doc['literal_tokens'],'source_text_sha256':doc['text_sha256']}
            x.append(a);y.append(c);b.append(d);rows.append(row)
        folder=self.root/('closed_test/panels' if split=='test' else 'panels');folder.mkdir(exist_ok=True)
        ap=folder/(name+'.npz');mp=folder/(name+'.jsonl');np.savez_compressed(ap,input_ids=np.array(x),targets=np.array(y),target_bytes=np.array(b))
        mp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        self.panels[name]={'split':split,'domain':self.docs[doc_ids[0]][2]['domain'],'distribution':distribution,'position':position,'selection_eligible':selection,
            'windows':len(rows),'unique_documents':len(set(doc_ids)),'targets':sum(r['target_count'] for r in rows),'target_raw_bytes':sum(r['raw_target_bytes'] for r in rows),'eos_targets':int((np.array(y)==2).sum()),'arrays':ref(self.root,ap),'metadata':ref(self.root,mp)}

    def primary(self):
        db=sqlite3.connect(f'file:{OLD/self.oldmanifest["splits"]["validation"]["database"]["path"]}?mode=ro',uri=True);db.row_factory=sqlite3.Row;chosen={}
        for domain in ('ru','en','code'):
            candidates=[dict(r) for r in db.execute('SELECT * FROM documents WHERE domain=? AND sequence_tokens>=4098',(domain,))]
            if domain=='code':candidates=[r for r in candidates if r['title'].endswith(('.c','.cc','.cpp','.h','.hpp'))]
            candidates.sort(key=lambda d:h('primary',domain,d['doc_id']));keys=[]
            for row in candidates:
                if len(keys)==N:break
                text=zlib.decompress(row['text']).decode();meta=json.loads(row['metadata_json']);doc={'doc_id':'m51val:'+row['doc_id'],'group_id':row['group_id'],'domain':domain,'source_family':'m51_validation','source_url':row['source_url'],'source_corpus_sha256':sha(OLD/'manifest.json'),'license':meta['license'],'changes':'Source prepared text unchanged; evaluation windows only.'}
                key=self.document(doc,text,'validation',check_near=False,minimum=4096)
                if key:keys.append(key)
            if len(keys)!=N:raise ValueError('Not enough independent long heldout documents for primary panel')
            chosen[domain]=keys
            for position in ('start','middle','end'):self.panel(f'id_{domain}_{position}',keys,position,'in_domain',selection=True)
        db.close();return chosen

    def new_wiki(self):
        props=sqlite3.connect(f'file:{INITIAL/"closed_test/preparation_dedup.sqlite"}?mode=ro',uri=True);counts=Counter()
        for language in ('en','ru'):
            sources=ROOT/'data/m5_1/sources-v1';path=next(sources.glob(language+'wiki-*-pages-articles-multistream2.*.bz2'));blobsha=sha(path);kept={'validation':[],'test':[]}
            with bz2.open(path,'rb') as raw:
                parser=ET.iterparse(raw,events=('start','end'));_,root=next(parser)
                for event,elem in parser:
                    if event!='end' or not elem.tag.endswith('}page'):continue
                    try:
                        self.budget()
                        if all(len(v)>=N for v in kept.values()):break
                        pid=int(elem.findtext('{*}id'));title=elem.findtext('{*}title') or ''
                        if elem.findtext('{*}ns')!='0' or elem.find('{*}redirect') is not None:continue
                        result=props.execute('SELECT qid FROM page_qid WHERE language=? AND page_id=?',(language,pid)).fetchone()
                        if not result:continue
                        group='wikidata:'+result[0]
                        if group in self.oldgroups or title.casefold() in self.oldtitles:self.rejected['old_wiki_group_or_title']+=1;continue
                        split=role_for(group)
                        if len(kept[split])>=N:continue
                        revision=elem.find('{*}revision');text=revision.findtext('{*}text') or ''
                        if len(text)>500000 or private_reason(text,wiki=True):self.rejected['new_wiki_privacy_or_length']+=1;continue
                        rid=revision.findtext('{*}id');doc={'doc_id':f'newwiki-{language}-{pid}-{rid}','domain':language,'group_id':group,'source_family':'new_wikipedia_snapshot','source_url':f'https://{language}.wikipedia.org/w/index.php?oldid={rid}',
                            'revision':rid,'revision_timestamp':revision.findtext('{*}timestamp'),'source_snapshot':'20261001','source_blob':path.name,'source_sha256':blobsha,'license':'CC-BY-SA-4.0','contributors_url':f'https://{language}.wikipedia.org/w/index.php?title='+title.replace(' ','_')+'&action=history','changes':'Declared M51 wikitext-to-prose extraction; no synthetic examples.'}
                        key=self.document(doc,plaintext(text,title),split,minimum=2048)
                        if key:kept[split].append(key)
                    finally:elem.clear();root.clear()
            for split,keys in kept.items():
                if len(keys)!=N:raise ValueError('Bounded second Wiki chunk did not produce enough genuinely new documents')
                name=f'new_{language}' if split=='test' else f'extra_{language}';self.panel(name,keys,'middle','new_source_holdout',split=split)
            counts[language]=sum(map(len,kept.values()));print(json.dumps({'phase':'new_wiki','language':language,'documents':counts[language]}),flush=True)
        props.close()

    def llvm(self):
        path=next((ROOT/'data/m5_1/sources-v1').glob('llvm-*.tar.gz'));revision=json.loads((ROOT/'data/m5_1/sources-v1/source_plan.json').read_text())['llvm_commit'];candidates={'lld':[],'lldb':[]};licenses={}
        with tarfile.open(path,'r|gz') as tar:
            for entry in tar:
                if not entry.isfile():continue
                p='/'.join(entry.name.split('/')[1:]);project=p.split('/')[0]
                if project not in candidates:continue
                if p.rsplit('/',1)[-1].upper().startswith(('LICENSE','COPYING','NOTICE')) and entry.size<200000:licenses[p]=tar.extractfile(entry).read();continue
                if not 2000<=entry.size<=250000 or not p.endswith(('.c','.cpp','.h','.hpp')):continue
                if any(x.lower() in ('test','tests','unittests','third_party','thirdparty','vendor','externals','examples') for x in p.split('/')):continue
                text=tar.extractfile(entry).read().decode('utf-8','strict')
                if private_reason(text) or re.search(r'(?i)(auto.generated|DO NOT EDIT)',text[:4000]):continue
                blocks=legal_blocks(text);lic=classification(text,blocks)
                if lic.get('requires_review'):self.rejected['cpp_unresolved_license']+=1;continue
                candidates[project].append((h('new_cpp',p),p,text,lic,blocks))
        for project,split in (('lld','validation'),('lldb','test')):
            keys=[]
            for _,p,text,lic,blocks in sorted(candidates[project]):
                if len(keys)==N:break
                doc={'doc_id':'newcpp:'+p,'domain':'code','group_id':'newproject:llvm13:'+project,'source_family':'llvm_'+project,'source_url':f'https://github.com/llvm/llvm-project/blob/{revision}/{p}','revision':revision,'source_blob':path.name,'license':lic['license'],'public_required_notices':blocks,'distribution_shift':'New entire compiler-project family, despite shared C++ language.'}
                key=self.document(doc,text,split,minimum=1025)
                if key:keys.append(key)
            if len(keys)!=N:raise ValueError('Not enough explicitly licensed new compiler-project documents')
            self.panel('new_cpp' if split=='test' else 'ood_cpp_lld',keys,'middle','project_shift',split=split)
        for name,value in licenses.items():(self.root/'licenses'/('LLVM-'+name.replace('/','_'))).write_bytes(value)

    def python(self):
        plan=json.loads((ROOT/'data/m5_2/sources-v1/source_plan.json').read_text());source=plan['sources']['cpython'];archive=ROOT/source['path'];py=[];prose=[];license_files={}
        with tarfile.open(archive,'r|gz') as tar:
            for entry in tar:
                if not entry.isfile():continue
                path='/'.join(entry.name.split('/')[1:]);base=path.rsplit('/',1)[-1]
                if base.upper().startswith(('LICENSE','COPYING','NOTICE')) and entry.size<500000:license_files[path]=tar.extractfile(entry).read();continue
                if not 2000<=entry.size<=300000:continue
                kind='python' if path.startswith('Lib/') and path.endswith('.py') else 'prose' if path.startswith(('Doc/howto/','Doc/tutorial/','Doc/library/','Doc/reference/','Doc/whatsnew/')) and path.endswith('.rst') else None
                if kind is None or any(p in ('data','vendor','venv','third_party','_pyrepl','idlelib') for p in path.split('/')):continue
                raw=tar.extractfile(entry).read()
                try:text=raw.decode('utf-8')
                except UnicodeError:continue
                if private_reason(text) or re.search(r'(?i)(auto.generated|automatically generated|generated (?:from|on)|DO NOT EDIT)',text[:4000]):continue
                if kind=='python':
                    parts=path.split('/');topic=python_topic(parts[2].removesuffix('.py') if parts[1]=='test' and len(parts)>2 else parts[1].removesuffix('.py'))
                    if topic in self.old_python_modules:continue
                    group='python-topic:'+topic
                    if re.search(r'(?i)(GNU (?:General|Lesser)|Mozilla Public|Apache License)',text[:4000]):continue
                    py.append((h('python',path),path,text,group))
                else:
                    topic=python_topic(Path(path).stem)
                    if topic in self.old_python_modules:continue
                    group='python-topic:'+topic
                    prose.append((h('prose',path),path,clean_rst(text),group))
        for kind,candidates in (('python',py),('prose_en',prose)):
            kept={'validation':[],'test':[]}
            for _,path,text,group in sorted(candidates):
                split=role_for(group)
                if len(kept[split])>=N:continue
                doc={'doc_id':'cpython313:'+path,'domain':'code' if kind=='python' else 'en','group_id':group,'source_family':'cpython_python' if kind=='python' else 'cpython_docs_prose',
                    'source_url':f'https://github.com/python/cpython/blob/{source["revision"]}/{path}','revision':source['revision'],'source_blob':archive.name,
                    'license':'Python-2.0/PSF historical stack; exact source notices retained','attribution':'Python Software Foundation and source contributors','changes':'RST prose markup/code directives removed for prose; Python source unchanged.',
                    'distribution_shift':'Published CPython source/tests' if kind=='python' else 'Official PSF technical documentation prose outside Wikipedia'}
                key=self.document(doc,text,split,minimum=1025)
                if key:kept[split].append(key)
                if all(len(x)>=N for x in kept.values()):break
            for split,keys in kept.items():
                if len(keys)!=N:raise ValueError('Not enough independent licensed CPython '+kind+' groups/documents')
                self.panel('new_'+kind if split=='test' else 'ood_'+kind,keys,'middle','out_of_distribution',split=split)
        if 'python_docs_ru' in plan['sources']:
            translation=plan['sources']['python_docs_ru'];candidates=[]
            with tarfile.open(ROOT/translation['path'],'r|gz') as tar:
                for entry in tar:
                    if not entry.isfile():continue
                    path='/'.join(entry.name.split('/')[1:])
                    if path=='README.md':(self.root/'licenses/Python-RU-README.txt').write_bytes(tar.extractfile(entry).read());continue
                    if not path.endswith('.po') or not path.startswith(('tutorial/','howto/','library/','reference/','whatsnew/')) or entry.size>1000000:continue
                    raw=tar.extractfile(entry).read()
                    try:translations=po_translations(raw.decode('utf-8'))
                    except UnicodeError:continue
                    topic=python_topic(Path(path).stem)
                    if topic in self.old_python_modules:continue
                    group='python-topic:'+topic
                    body=clean_rst('\n\n'.join(translations));candidates.append((h('ru-prose',path),path,body,group,hashlib.sha256(raw).hexdigest()))
            kept={'validation':[],'test':[]}
            for _,path,text,group,rawsha in sorted(candidates):
                split=role_for(group)
                if len(kept[split])>=N:continue
                doc={'doc_id':'pythonru:'+path,'domain':'ru','group_id':group,'source_family':'python_docs_ru',
                    'source_url':f'https://github.com/python/python-docs-ru/blob/{translation["revision"]}/{path}',
                    'revision':translation['revision'],'source_file_sha256':rawsha,'source_blob':Path(translation['path']).name,
                    'license':'PSF original documentation + CC0 translator contributions (official documentation contribution agreement)',
                    'attribution':'Python Software Foundation and Russian documentation contributors',
                    'changes':'Completed nonfuzzy gettext translations only; PO metadata/source strings excluded; RST markup/code directives removed.'}
                key=self.document(doc,text,split,minimum=1025)
                if key:kept[split].append(key)
                if all(len(v)>=N for v in kept.values()):break
            for split,keys in kept.items():
                if not keys:
                    self.rejected['optional_ru_prose_unavailable_'+split]+=1;continue
                self.panel('new_prose_ru' if split=='test' else 'ood_prose_ru',keys,'middle','out_of_distribution',split=split)
        for name,value in license_files.items():(self.root/'licenses'/('CPython-'+name.replace('/','_'))).write_bytes(value)
        return plan

    def finalize(self,source_plan):
        for db,_ in self.db.values():db.commit();db.close()
        self.near.new.close();self.near.old.close()
        # This private dedup scratch contains source-curation text, not panel input;
        # move it under the closed-data boundary instead of exposing test prose.
        (self.root/'curation-dedup.sqlite').rename(self.root/'closed_test/curation-dedup.sqlite')
        selection=sorted(k for k,v in self.panels.items() if v['selection_eligible'])
        manifest={'schema_version':1,'kind':KIND,'sequence_length':LENGTH,'seed':SEED,'tokenizer_sha256':TOKENIZER_SHA256,'selection_panels':selection,
            'selection_rule':'Macro mean across the9primaryM51validation domain×position panels only; extra/OOD panels descriptive, no selection byclosedtest.',
            'panels':self.panels,'documents':{s:ref(self.root,p) for s,(_,p) in self.db.items()},'old_corpus_sha256':sha(OLD/'manifest.json'),
            'old_exclusion_groups':len(self.oldgroups),'old_exclusion_document_ids':len(self.oldids),'rejections':dict(self.rejected),'new_source_plan':source_plan,
            'privacy':'Fixed Unicode email/phone/key/identifier and likely-biography whole-document filters on every new source before role assignment; no matched values logged.',
            'dedup':'AllM50/M51initialseen exact+near sketches readonly; allnewsourceDocs cross-role exact+near checked; 64bottomsketch/8bands/fullJaccard>=.80 bounded64candidates.',
            'primary_dependence':'The same16documents/domain recur atstart/middle/end; cluster uncertainty bydoc_id, not by144independentrows.',
            'primary_rule':'Choose16M51validationdocs/domain≥4096literal tokens byseededSHA; exact1024targetstart/mid/end, no targetoverlap withinchosenDoc.',
            'optional_ru_nonwiki_prose':'Official pinned Python RU translation branch included when present; only completed nonfuzzy entries, no fabricated translation revisions.',
            'prepare_source_sha256':sha(Path(__file__)),'loader_source_sha256':sha(ROOT/'training/m52_panels.py'),'elapsed_s':time.time()-self.started,
            'upstream_human_authorship_verified':False,'scope':'Authentic published source windows; no private conversations or synthetic examples added. No assertion of verified human authorship of every upstream line.'}
        dump(self.root/'manifest.json',manifest);print(json.dumps({'completed':True,'panels':len(self.panels),'manifest_sha256':sha(self.root/'manifest.json'),'elapsed_s':manifest['elapsed_s']}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=ROOT/'data/m5_2/panels-v1');a=p.parse_args();b=Builder(a.output_dir)
    try:
        b.primary();print(json.dumps({'phase':'primary_ready','windows':144}),flush=True);b.new_wiki();b.llvm();plan=b.python();b.finalize(plan)
    except BaseException as error:
        dump(b.root/'preparation_failed.json',{'error':repr(error),'elapsed_s':time.time()-b.started,'rejections':dict(b.rejected),'curated_documents':len(b.docs),'panels_prepared':sorted(b.panels),'model_or_GPU_run':False});raise

if __name__=='__main__':main()
