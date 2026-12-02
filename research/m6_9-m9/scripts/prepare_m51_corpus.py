"""Streaming official-dump M5.1 corpus preparation under a fixed45minute budget.

Public source attribution/licenses are metadata, never prompts. Obvious PII and
credentials reject whole documents; matched values are never logged. Each
accepted literal occurrence is stored once, with exact ByteLevel byte counts.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import bz2
import gzip
import hashlib
import heapq
import json
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import sys
import tarfile
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zlib

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,'/tmp/alice-m51-python-deps')
import mwparserfromhell
import numpy as np
from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER,TOKENIZER_SHA256,token_byte_lengths
from training.m51_corpus import VERSION,sha
from scripts.fetch_m51_sources import Downloader,dump

DOMAIN_TARGETS={'ru':40_000_000,'en':40_000_000,'code':20_000_000}
SEED=5150
RE_EMAIL=re.compile(r'(?i)\b[A-Z0-9.!#$%&\x27*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)*\.[A-Z]{2,}\b')
RE_PHONE=re.compile(r'(?i)(?:\b(?:phone|telephone|телефон|тел\.)\s*[:=]?\s*[+()\d][\d ()\t.-]{6,}\d|\+\d[\d ()\t.-]{8,18}\d)')
RE_SECRET=re.compile(r'(?i)(?:-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|(?:api[_-]?key|access[_-]?token|client[_-]?secret|password)\s*[:=]\s*[\x22\x27][A-Za-z0-9+/=_-]{16,}[\x22\x27])')
RE_ID=re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
RE_BIO=re.compile(r'(?i)(?:\[\[(?:Category:Living people|Категория:Википедия:Биографии современников)|\|\s*(?:birth[_ ]date|death[_ ]date|дата[_ ]рождения|место[_ ]рождения)\s*=|\{\{\s*(?:Infobox[ _]+(?:person|scientist|officeholder|football|actor|writer|musical artist)|Персона|Писатель|Учёный|Военный деятель|Спортсмен))')


def privacy_reason(text,*,wiki=False):
    if wiki and RE_BIO.search(text):return 'likely_biography'
    for reason,pattern in (('obvious_email',RE_EMAIL),('obvious_phone',RE_PHONE),('credential_pattern',RE_SECRET),('identifier_pattern',RE_ID)):
        if pattern.search(text):return reason
    return None


def plaintext(wikitext,title):
    # Non-text media, quoted third-party passages, references, and templates are
    # excluded before extracting genuine human-written article prose.
    code=mwparserfromhell.parse(wikitext)
    for tag in list(code.filter_tags(recursive=True)):
        if str(tag.tag).strip().lower() in {'ref','references','math','score','timeline','gallery','table','blockquote'}:
            try:code.remove(tag,recursive=True)
            except ValueError:pass
    for link in list(code.filter_wikilinks(recursive=True)):
        if re.match(r'(?i)^(file|image|файл|изображение|category|категория)\s*:',str(link.title).strip()):
            try:code.remove(link,recursive=True)
            except ValueError:pass
    text=code.strip_code(normalize=True,collapse=True)
    paragraphs=[' '.join(p.split()) for p in text.splitlines()]
    return title+'\n\n'+'\n\n'.join(p for p in paragraphs if p)+'\n'


def fingerprint(text,domain):
    normalized=text if domain=='code' else ' '.join(text.casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def features(text,domain):
    value=text if domain=='code' else text.casefold()
    tokens=re.findall(r'\w+|[^\w\s]',value) if domain=='code' else re.findall(r'\w+',value)
    if len(tokens)<5:return {hashlib.blake2b(value.encode(),digest_size=8).digest()}
    return {hashlib.blake2b(' '.join(tokens[i:i+5]).encode(),digest_size=8).digest() for i in range(len(tokens)-4)}


def split_for(group):
    n=int.from_bytes(hashlib.sha256(f'{SEED}:{group}'.encode()).digest()[:8],'big')%100
    return 'test' if n<2 else 'validation' if n<5 else 'train'


def code_group(path):
    parts=path.split('/')
    # Related public headers/source of one compiler subsystem share a split.
    project=parts[0]
    if parts[1]=='include':component=parts[3] if len(parts)>3 else 'include'
    else:component=parts[2] if len(parts)>2 else 'lib'
    return 'llvm13:'+project+':'+component


class Preparation:
    def __init__(self,root,sources):
        self.root=Path(root);self.sources=Path(sources);self.plan=json.loads((self.sources/'source_plan.json').read_text())
        self.ledger=json.loads((self.sources/'download_ledger.json').read_text());self.started=self.ledger['started_unix'];self.timer=time.time()
        if (self.root/'manifest.json').exists() or (self.root/'work.sqlite').exists():raise FileExistsError('Use a new immutable corpus root; verified raw source downloads are resumable')
        self.root.mkdir(parents=True,exist_ok=True);os.chmod(self.root,0o700);(self.root/'closed_test').mkdir(exist_ok=True);os.chmod(self.root/'closed_test',0o700)
        self.tokenizer=NativeTokenizer(TOKENIZER);self.lengths=token_byte_lengths(self.tokenizer)
        self.counts=Counter();self.rejections=Counter();self.stats=defaultdict(Counter);self.frequencies=np.zeros((3,3,32768),dtype=np.uint64)
        self.db={};self.shards={};self.open_shards={};self.doc_no=0;self.group_splits={};self.source_processing=[]
        self.work=sqlite3.connect(self.root/'work.sqlite');self.work.execute('PRAGMA journal_mode=WAL');self.work.execute('PRAGMA synchronous=NORMAL')
        self.work.executescript('CREATE TABLE seen(doc_id TEXT PRIMARY KEY,exact TEXT UNIQUE,sketch BLOB,text BLOB,domain TEXT);CREATE TABLE bands(band BLOB,doc_id TEXT);CREATE INDEX band_lookup ON bands(band);CREATE TABLE page_qid(language TEXT,page_id INTEGER,qid TEXT,PRIMARY KEY(language,page_id));CREATE TABLE code_stage(path TEXT PRIMARY KEY,rank TEXT,content BLOB);')
        for split in ('train','validation','test'):
            relative=Path('closed_test/test.sqlite') if split=='test' else Path(split+'.sqlite');db=sqlite3.connect(self.root/relative)
            db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL')
            db.executescript('CREATE TABLE documents(doc_no INTEGER PRIMARY KEY,doc_id TEXT UNIQUE,domain TEXT,group_id TEXT,source_id TEXT,title TEXT,source_url TEXT,revision TEXT,token_shard TEXT,token_offset INTEGER,sequence_tokens INTEGER,text_utf8_bytes INTEGER,text_sha256 TEXT,order_key TEXT,text BLOB,metadata_json TEXT);CREATE INDEX doc_order ON documents(order_key,doc_id);')
            self.db[split]=(db,relative)
        old=json.loads((ROOT/'data/m5_0/corpus-v1/manifest.json').read_text());self.old_ids={'en':set(),'ru':set()};self.old_titles=set();self.old_qids=set()
        for doc in old['documents']:
            if doc['domain'] in ('en','ru'):
                self.old_ids[doc['domain']].add(int(doc['id'].split('-')[2]));self.old_titles.add(doc['title'].casefold())
            text=(ROOT/'data/m5_0/corpus-v1'/doc['text_path']).read_text()
            self.register_seen('M50:'+doc['id'],text,doc['domain'])
        self.work.commit()

    def budget(self):
        if time.time()-self.started>2700:raise TimeoutError('Declared45minute fetch+processing deadline')
        if shutil.disk_usage(self.root).free<100*1024**3:raise RuntimeError('100GiB free disk floor')

    def bands(self,sketch):return [hashlib.blake2b(sketch[i:i+64],digest_size=8).digest() for i in range(0,len(sketch),64)]

    def register_seen(self,doc_id,text,domain,grams=None):
        grams=features(text,domain) if grams is None else grams;sketch=b''.join(heapq.nsmallest(64,grams))
        self.work.execute('INSERT INTO seen VALUES(?,?,?,?,?)',(doc_id,fingerprint(text,domain),sketch,zlib.compress(text.encode(),1),domain))
        self.work.executemany('INSERT INTO bands VALUES(?,?)',[(b,doc_id) for b in self.bands(sketch)])

    def duplicate(self,doc_id,text,domain):
        old=self.work.execute('SELECT doc_id FROM seen WHERE exact=?',(fingerprint(text,domain),)).fetchone()
        if old:return 'exact_duplicate',None
        grams=features(text,domain);sketch=b''.join(heapq.nsmallest(64,grams));band=self.bands(sketch)
        marks=','.join('?' for _ in band)
        candidates=self.work.execute(f'SELECT DISTINCT doc_id FROM bands WHERE band IN ({marks}) LIMIT 64',band).fetchall()
        current=set(sketch[i:i+8] for i in range(0,len(sketch),8))
        for (candidate,) in candidates:
            old_sketch,compressed,old_domain=self.work.execute('SELECT sketch,text,domain FROM seen WHERE doc_id=?',(candidate,)).fetchone()
            old_set={old_sketch[i:i+8] for i in range(0,len(old_sketch),8)}
            if len(current&old_set)/max(1,min(len(current),len(old_set)))<.65:continue
            old_grams=features(zlib.decompress(compressed).decode(),old_domain)
            if len(grams&old_grams)/max(1,len(grams|old_grams))>=.80:return 'near_duplicate',None
        return None,grams

    def map_qids(self):
        pattern=re.compile(rb"\((\d+),'wikibase_item','(Q\d+)'(?:,|\))")
        for language,maximum in (('en',151573),('ru',1042043)):
            path=next(self.sources.glob(language+'wiki-*-page_props.sql.gz'));batch=[];kept=0
            with gzip.open(path,'rb') as h:
                for number,line in enumerate(h):
                    if number%100000==0:self.budget()
                    if b'wikibase_item' not in line:continue
                    for match in pattern.finditer(line):
                        page=int(match[1])
                        if page<=maximum or page in self.old_ids[language]:
                            qid=match[2].decode();batch.append((language,page,qid));kept+=1
                            if page in self.old_ids[language]:self.old_qids.add(qid)
                    if len(batch)>=10000:self.work.executemany('INSERT OR REPLACE INTO page_qid VALUES(?,?,?)',batch);batch=[]
            self.work.executemany('INSERT OR REPLACE INTO page_qid VALUES(?,?,?)',batch);self.work.commit()
            print(json.dumps({'phase':'qid_groups','language':language,'mapped_pages':kept,'elapsed_s':time.time()-self.timer}),flush=True)

    def shard(self,split,domain,n):
        key=(split,domain);old=self.open_shards.get(key)
        if old is None or old['sequence_tokens']+n>4_000_000:
            if old:old['tokens_handle'].flush();old['bytes_handle'].flush();old['tokens_handle'].close();old['bytes_handle'].close()
            number=sum(v['split']==split and v['domain']==domain for v in self.shards.values())
            folder=Path('closed_test/shards') if split=='test' else Path('shards');(self.root/folder).mkdir(exist_ok=True)
            name=f'{split}-{domain}-{number:04d}';tp=folder/(name+'.tokens.u16');bp=folder/(name+'.bytes.u16')
            old={'split':split,'domain':domain,'sequence_tokens':0,'tokens_path':tp,'bytes_path':bp,
                'tokens_handle':(self.root/tp).open('wb'),'bytes_handle':(self.root/bp).open('wb'),'key':name}
            self.shards[name]=old;self.open_shards[key]=old
        return old

    def accept(self,record,text):
        self.budget();domain=record['domain']
        if self.counts[domain]>=DOMAIN_TARGETS[domain]:return False
        reason=privacy_reason(text)
        if reason:self.rejections[reason]+=1;return False
        if len(text)<1000 or len(text)>500000:self.rejections['document_length_filter']+=1;return False
        reason,grams=self.duplicate(record['id'],text,domain)
        if reason:self.rejections[reason]+=1;return False
        ids=self.tokenizer.encode(text)
        if len(ids)<512 or len(ids)>131072:self.rejections['token_length_filter']+=1;return False
        if any(i<7 for i in ids):self.rejections['reserved_control_id']+=1;return False
        if self.tokenizer.decode(ids)!=text:self.rejections['BPE_roundtrip']+=1;return False
        byte_counts=self.lengths[np.array(ids,dtype=np.int64)];raw=text.encode()
        if int(byte_counts.sum())!=len(raw):raise ValueError('Literal ByteLevel byte accounting failed')
        group=record['group'];split=split_for(group)
        old=self.group_splits.setdefault(group,split)
        if old!=split:raise ValueError('Related group crossed splits')
        shard=self.shard(split,domain,len(ids)+2);offset=shard['sequence_tokens'];all_ids=np.array([1,*ids,2],dtype='<u2');all_bytes=np.array([0,*byte_counts,0],dtype='<u2')
        all_ids.tofile(shard['tokens_handle']);all_bytes.tofile(shard['bytes_handle']);shard['sequence_tokens']+=len(all_ids)
        order=hashlib.sha256(f'{SEED}:{record["id"]}'.encode()).hexdigest();self.doc_no+=1
        self.db[split][0].execute('INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(self.doc_no,record['id'],domain,group,
            record['source_id'],record['title'],record['source_url'],record['revision'],shard['key'],offset,len(all_ids),len(raw),hashlib.sha256(raw).hexdigest(),order,zlib.compress(raw,1),json.dumps(record,ensure_ascii=False)))
        self.register_seen(record['id'],text,domain,grams);self.counts[domain]+=len(ids)
        s=self.stats[split,domain];s.update({'documents':1,'literal_tokens':len(ids),'supervised_targets':len(ids)+1,'utf8_bytes':len(raw),'characters':len(text)})
        np.add.at(self.frequencies[('train','validation','test').index(split),('ru','en','code').index(domain)],np.array(ids),1)
        if self.doc_no%250==0:
            self.checkpoint();print(json.dumps({'phase':'accepted','documents':self.doc_no,'literal_tokens':dict(self.counts),'rejections':dict(self.rejections),'elapsed_s':round(time.time()-self.timer,1)}),flush=True)
        return True

    def checkpoint(self):
        for shard in self.open_shards.values():shard['tokens_handle'].flush();shard['bytes_handle'].flush()
        for db,_ in self.db.values():db.commit()
        self.work.commit();dump(self.root/'preparation_progress.json',{'documents':self.doc_no,'literal_tokens':dict(self.counts),'rejections':dict(self.rejections),'elapsed_s':time.time()-self.timer})

    def wiki(self,language,path):
        started=time.time();pages=0
        with bz2.open(path,'rb') as h:
            context=ET.iterparse(h,events=('start','end'));_,root=next(context)
            for event,elem in context:
                if event!='end' or not elem.tag.endswith('}page'):continue
                pages+=1
                try:
                    self.budget()
                    if self.counts[language]>=DOMAIN_TARGETS[language]:break
                    ns=elem.find('{*}ns');title=elem.findtext('{*}title') or '';pid=int(elem.findtext('{*}id'))
                    if ns is None or ns.text!='0' or elem.find('{*}redirect') is not None:continue
                    q=self.work.execute('SELECT qid FROM page_qid WHERE language=? AND page_id=?',(language,pid)).fetchone()
                    if not q:self.rejections['missing_qid']+=1;continue
                    qid=q[0]
                    if pid in self.old_ids[language] or qid in self.old_qids or title.casefold() in self.old_titles:self.rejections['M50_related_group']+=1;continue
                    rev=elem.find('{*}revision');raw=rev.findtext('{*}text') or ''
                    if not raw or len(raw)>1000000:self.rejections['raw_wiki_length']+=1;continue
                    why=privacy_reason(raw,wiki=True)
                    if why:self.rejections[why]+=1;continue
                    text=plaintext(raw,title);rid=rev.findtext('{*}id')
                    record={'id':f'wiki-{language}-{pid}-{rid}','domain':language,'group':'wikidata:'+qid,
                        'title':title,'source_id':path.name,'revision':rid,'revision_timestamp':rev.findtext('{*}timestamp'),
                        'source_url':f'https://{language}.wikipedia.org/w/index.php?oldid={rid}',
                        'contributors_url':f'https://{language}.wikipedia.org/w/index.php?title='+urllib.parse.quote(title)+'&action=history',
                        'attribution':f'{language}.wikipedia.org contributors, {title}','license':'CC-BY-SA-4.0',
                        'license_url':'https://creativecommons.org/licenses/by-sa/4.0/','qid':qid,
                        'changes':'Wikitext templates/media/references/math/quotes removed; prose whitespace normalized; original title prefixed.'}
                    self.accept(record,text)
                finally:elem.clear();root.clear()
        self.checkpoint();self.source_processing.append({'source':path.name,'pages_seen':pages,'domain':language,
            'whole_source_download_verified':True,'processed_until_domain_cap':self.counts[language]>=DOMAIN_TARGETS[language],'processing_s':time.time()-started})

    def stage_code(self):
        archive=next(self.sources.glob('llvm-*.tar.gz'));n=0
        with tarfile.open(archive,'r|gz') as tar:
            for item in tar:
                if not item.isfile() or not 1000<=item.size<=500000:continue
                path='/'.join(item.name.split('/')[1:]);parts=path.split('/')
                if not any(path.startswith(p) for p in ('llvm/lib/','llvm/include/llvm/','clang/lib/','clang/include/clang/')):continue
                if any(p.lower() in {'test','tests','unittests','benchmark','benchmarks','third_party','thirdparty','vendor','externals','examples'} for p in parts):continue
                if not path.endswith(('.c','.cc','.cpp','.h','.hpp','.py')):continue
                self.budget();raw=tar.extractfile(item).read()
                try:text=raw.decode('utf-8')
                except UnicodeError:self.rejections['code_non_utf8']+=1;continue
                why=privacy_reason(text)
                if why:self.rejections[why]+=1;continue
                if re.search(r'(?i)(?:automatically generated|auto-generated|DO NOT EDIT)',text[:4000]):self.rejections['generated_code_header']+=1;continue
                rank=hashlib.sha256(f'{SEED}:{path}'.encode()).hexdigest()
                self.work.execute('INSERT INTO code_stage VALUES(?,?,?)',(path,rank,zlib.compress(raw,1)));n+=1
                if n%1000==0:self.work.commit();print(json.dumps({'phase':'code_stage','documents':n}),flush=True)
        self.work.commit()
        for path,_,raw in self.work.execute('SELECT * FROM code_stage ORDER BY rank,path'):
            if self.counts['code']>=DOMAIN_TARGETS['code']:break
            self.budget();text=zlib.decompress(raw).decode();notice=''
            # Preserve required attribution outside training, retain authentic code.
            if text.lstrip().startswith('//'):
                lines=text.splitlines(keepends=True);end=0
                for i,line in enumerate(lines):
                    if line.lstrip().startswith('//') or not line.strip():end=i+1
                    else:break
                prefix=''.join(lines[:end])
                if 'SPDX-License' in prefix or 'Copyright' in prefix or 'LLVM Project' in prefix:notice=prefix;text=''.join(lines[end:])
            record={'id':'llvm13:'+path,'domain':'code','group':code_group(path),'source_id':archive.name,'title':path,
                'revision':self.plan['llvm_commit'],'source_url':f'https://github.com/llvm/llvm-project/blob/{self.plan["llvm_commit"]}/{path}',
                'contributors_url':f'https://github.com/llvm/llvm-project/commits/{self.plan["llvm_commit"]}/{path}',
                'license':'Apache-2.0 WITH LLVM-exception','license_url':'https://llvm.org/LICENSE.txt',
                'attribution':'LLVM Project contributors; original source copyright/SPDX notice retained in metadata','attribution_notice':notice,
                'changes':'Leading LLVM license header moved to attribution metadata; code whitespace/indentation retained.'}
            self.accept(record,text)
        self.source_processing.append({'source':archive.name,'staged_code_files':n,'domain':'code','whole_source_download_verified':True})

    def indexes(self,db,split,length):
        rows={d:list(db.execute('SELECT doc_no,sequence_tokens FROM documents WHERE domain=? ORDER BY order_key,doc_id',(d,))) for d in DOMAIN_TARGETS}
        depth={d:0 for d in rows};cursor={d:0 for d in rows};done={d:False for d in rows};target_counts=Counter()
        def next_window(domain):
            docs=rows[domain]
            while docs:
                if cursor[domain]>=len(docs):cursor[domain]=0;depth[domain]+=1
                no,n=docs[cursor[domain]];cursor[domain]+=1;start=depth[domain]*length
                if start<n-1:return no,start,min(length,n-1-start)
                if cursor[domain]==len(docs) and all(depth[domain]*length>=n-1 for _,n in docs):break
            done[domain]=True;return None
        pending={d:next_window(d) for d in rows};weights={'ru':.4,'en':.4,'code':.2};count=0
        folder=Path('closed_test/indexes') if split=='test' else Path('indexes');(self.root/folder).mkdir(exist_ok=True)
        path=folder/f'{split}-s{length}-seed{SEED}.windows.i64'
        with (self.root/path).open('wb') as h:
            while any(v is not None for v in pending.values()):
                domain=min((d for d,v in pending.items() if v is not None),key=lambda d:(target_counts[d]/weights[d],('ru','en','code').index(d)))
                row=pending[domain];np.array(row,dtype='<i8').tofile(h);count+=1;target_counts[domain]+=row[2];pending[domain]=next_window(domain)
        return {'path':str(path),'bytes':(self.root/path).stat().st_size,'sha256':sha(self.root/path),'count':count,'actual_targets_by_domain':dict(target_counts)}

    def finalize(self,reason):
        self.checkpoint()
        for shard in self.open_shards.values():shard['tokens_handle'].close();shard['bytes_handle'].close()
        def ref(path):return {'path':str(path),'bytes':(self.root/path).stat().st_size,'sha256':sha(self.root/path)}
        shards={}
        for name,s in self.shards.items():shards[name]={'split':s['split'],'domain':s['domain'],'sequence_tokens':s['sequence_tokens'],'tokens':ref(s['tokens_path']),'byte_counts':ref(s['bytes_path'])}
        splits={}
        for split,(db,path) in self.db.items():
            db.commit();indexes={str(length):self.indexes(db,split,length) for length in (256,512,1024)}
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close()
            splits[split]={'database':ref(path),'documents':sum(self.stats[split,d]['documents'] for d in DOMAIN_TARGETS),
                'literal_tokens':sum(self.stats[split,d]['literal_tokens'] for d in DOMAIN_TARGETS),
                'supervised_targets':sum(self.stats[split,d]['supervised_targets'] for d in DOMAIN_TARGETS),'indexes':indexes}
        frequency_path=self.root/'train_frequencies.npz';np.savez_compressed(frequency_path,counts=self.frequencies)
        total_train=self.frequencies[0].sum(axis=0);rare=total_train<=5;unseen=total_train==0;audit={}
        for si,split in enumerate(('train','validation','test')):
            audit[split]={}
            for di,domain in enumerate(('ru','en','code')):
                s=dict(self.stats[split,domain]);n=s.get('literal_tokens',0);b=s.get('utf8_bytes',0);c=s.get('characters',0);f=self.frequencies[si,di]
                audit[split][domain]={**s,'bytes_per_token':b/n if n else None,'characters_per_token':c/n if n else None,
                    'rare_train_count_le5_occurrences':int(f[rare].sum()),'rare_train_count_le5_fraction':float(f[rare].sum()/n) if n else None,
                    'unseen_train_count0_occurrences':int(f[unseen].sum()),'max_train_token_frequency':int(total_train.max())}
        self.work.execute('DELETE FROM code_stage');self.work.commit();self.work.execute('PRAGMA wal_checkpoint(TRUNCATE)');self.work.close()
        (self.root/'work.sqlite').rename(self.root/'closed_test/preparation_dedup.sqlite')
        licenses=self.root/'licenses';licenses.mkdir(exist_ok=True)
        for name in ('llvm-LICENSE.txt','clang-LICENSE.txt','CC-BY-SA-4.0.html','Wikimedia-Terms.html'):shutil.copyfile(self.sources/name,licenses/name)
        ledger=json.loads((self.sources/'download_ledger.json').read_text())
        manifest={'schema_version':1,'kind':VERSION,'order_seed':SEED,'tokenizer':{'sha256':TOKENIZER_SHA256,'vocabulary':32768},
            'sources':ledger['files'],'network_payload_bytes':ledger['network_payload_bytes'],'source_processing':self.source_processing,
            'constraints_sha256':sha(ROOT/'docs/evidence/m5_1/corpus_constraints.json'),'stop_reason':reason,
            'literal_token_occurrences':sum(self.counts.values()),'domain_targets':DOMAIN_TARGETS,'actual_domain_tokens':dict(self.counts),
            'shards':shards,'splits':splits,'statistics':audit,'rejections':dict(self.rejections),'frequencies':ref(Path('train_frequencies.npz')),
            'privacy':'Whole document rejection of explicit email/phone/credential/identifier patterns; Wikipedia biography infobox/birth/living-category filter. Public required attribution retained only as metadata. No claim of exhaustive PII detection.',
            'dedup':'AllM50 docs seeded; normalized exact SHA256 and64-hash word5gram bottom sketch,8bands,fullJaccard>=.80 candidates (max64); before deterministicWikidataQID/compiler-subsystem group split.',
            'closed_test':'Explicit allow_closed_test required; test SQLite/shards/indexes isolated under0700closed_test; never used for model selection.',
            'rare_policy':'Train-only global normal-token occurrence frequency<=5; unseen==0. BOS/EOS excluded from frequency denominator, supervised EOS has0rawbytes.',
            'prepare_source_sha256':sha(Path(__file__)),'loader_source_sha256':sha(ROOT/'training/m51_corpus.py'),
            'parser':json.loads((ROOT/'data/m5_1/source-metadata/parser_dependency.json').read_text()),
            'elapsed_processing_s':time.time()-self.timer,'elapsed_fetch_processing_s':time.time()-self.started}
        dump(self.root/'tokenizer_audit.json',{'predeclared_rare_threshold':5,'statistics':audit})
        dump(self.root/'manifest.json',manifest)
        (self.root/'NOTICE.txt').write_text('M5.1 authentic public corpus. Per-document revision/source/contributor URLs, copyright notices, and declared changes are in split SQLite metadata_json. Wikipedia adaptations CC BY-SA4.0; LLVM Apache2.0 WITH LLVM exceptions. Full source licenses are in licenses/. No private conversations or model-generated examples. Corpus terms do not determine trained-weight licensing.\n')
        print(json.dumps({'completed':True,'manifest_sha256':sha(self.root/'manifest.json'),'actual_tokens':dict(self.counts),'documents':self.doc_no,'stop_reason':reason}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=ROOT/'data/m5_1/corpus-v1');p.add_argument('--sources',type=Path,default=ROOT/'data/m5_1/sources-v1');a=p.parse_args()
    prep=Preparation(a.output_dir,a.sources);reason='source/domain limits reached'
    try:
        prep.map_qids()
        for language in ('en','ru'):
            planned=[r for r in prep.plan['files'] if r.get('purpose','').startswith(language+'-articles-')]
            for row in planned:
                if prep.counts[language]>=DOMAIN_TARGETS[language]:break
                path=a.sources/row['key']
                if not path.exists():
                    downloader=Downloader(a.sources);downloader.fetch(**{k:v for k,v in row.items() if k!='initial'})
                prep.wiki(language,path)
        prep.stage_code()
    except TimeoutError as e:reason=str(e)
    except KeyboardInterrupt:reason='explicitly interrupted; accepted nonrepeated corpus sealed at actual counts'
    prep.finalize(reason)

if __name__=='__main__':main()
