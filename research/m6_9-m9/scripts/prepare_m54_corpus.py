"""Bounded streaming M5.4 extension; authentic source text, no replay fillers.

All historical sources/data remain read-only. New source groups are excluded
against every M50/M51/M52 role before deterministic splitting. Heldout source
curation uses no neural model or test metric.
"""
from __future__ import annotations
import argparse,bz2,hashlib,heapq,json,os,re,shutil,sqlite3,sys,tarfile,time,urllib.parse,xml.etree.ElementTree as ET,zlib
from collections import Counter,defaultdict
from pathlib import Path
if __name__=='__main__':os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,'/tmp/alice-m51-python-deps')
import numpy as np
from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER,TOKENIZER_SHA256,token_byte_lengths
from training.m51_corpus import VERSION,sha
from training.m54_corpus import KIND,OLD_SHA
from training.m53_corpus import M53Corpus
from scripts.prepare_m51_corpus import Preparation,features,fingerprint,plaintext
from scripts.prepare_m52_panels import private_reason
from scripts.fetch_m54_sources import dump
OLD=ROOT/'data/m5_3/corpus-v2-qualified';INITIAL=ROOT/'data/m5_1/corpus-v1';M51=ROOT/'data/m5_1/corpus-v2-qualified';M52=ROOT/'data/m5_2/panels-v1'
TRAIN_CAP={'ru':300000000,'en':300000000,'code':120000000};BUCKET_CAP={'narrative':180000000,'code':120000000,'education_technical':40000000,'cached_new_wikipedia':80000000};ORDER_SEED=5150;SPLIT_SEED=5450


def ref(root,p):return {'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p)}
def split_for(group):
 n=int.from_bytes(hashlib.sha256(f'{SPLIT_SEED}:{group}'.encode()).digest()[:8],'big')%100
 return 'test' if n<3 else 'validation' if n<6 else 'train'
def clean_prose(text):
 lines=text.splitlines();out=[];fence=None;front=False
 for line in lines:
  s=line.strip()
  if s in ('+++','---') and (front or not out):front=not front;continue
  if front:continue
  if s.startswith('```') or s in ('----','....'):
   mark='```' if s.startswith('```') else s;fence=None if fence==mark else mark;continue
  if fence:continue
  if s.startswith(('//',':','[source','[subs','include::','{{#include','>','<!--','image::','{{<')):continue
  if not s:continue
  if s.startswith('[') and s.endswith(']'):continue
  s=re.sub(r'^={1,6}\s*','',s);s=re.sub(r'^#{1,6}\s*','',s)
  s=re.sub(r'\[([^\]]+)\]\([^)]*\)',r'\1',s);s=re.sub(r'https?://[^\s\[]+\[([^\]]+)\]',r'\1',s)
  s=re.sub(r'link:[^\s\[]+\[([^\]]+)\]',r'\1',s);s=s.replace('`','').replace('*','')
  if s:out.append(s)
 return '\n\n'.join(out)+'\n'
def strip_header(text):
 lines=text.splitlines(keepends=True);end=0;block=False
 for i,line in enumerate(lines):
  s=line.lstrip()
  if s.startswith('/*'):block=True
  if block or s.startswith(('#','//')) or not s.strip():
   end=i+1
   if '*/' in line:block=False
  else:break
 header=''.join(lines[:end])
 if re.search(r'(?i)(copyright|license|SPDX|all rights|permission|distributed under|public domain)',header):return ''.join(lines[end:]),header
 return text,''


class Builder(Preparation):
 def __init__(self,root,sources):
  self.combined=Path(root);self.root=self.combined/'extension';self.sources=Path(sources);self.plan=json.loads((self.sources/'source_plan.json').read_text());self.ledger=json.loads((self.sources/'download_ledger.json').read_text());self.started=self.ledger['first_bulk_unix'];self.timer=time.time();self.executed_source_sha256=sha(Path(__file__));snapshot=ROOT/'docs/evidence/m5_4/prepare_m54_executed_source.py';snapshot.write_bytes(Path(__file__).read_bytes())
  if self.combined.exists():raise FileExistsError('Use a new immutable M54 corpus root')
  self.root.mkdir(parents=True);self.combined.chmod(0o700);(self.root/'closed_test').mkdir();(self.root/'closed_test').chmod(0o700);(self.root/'licenses').mkdir()
  self.tokenizer=NativeTokenizer(TOKENIZER);self.lengths=token_byte_lengths(self.tokenizer);self.counts=Counter();self.rejections=Counter();self.stats=defaultdict(Counter);self.frequencies=np.zeros((3,3,32768),dtype=np.uint64);self.shards={};self.open_shards={};self.doc_no=0;self.group_splits={};self.source_processing=[];self.source_refs={};self.project_counts=Counter();self.bucket_counts=Counter();self.wiki_counts=Counter();self.new_train_targets=0;self.max_new_train=650000000-238623371;self.target_new_train=600000000-238623371
  self.work=sqlite3.connect(self.root/'curation.sqlite');self.work.execute('PRAGMA synchronous=NORMAL');self.work.executescript('CREATE TABLE seen(doc_id TEXT PRIMARY KEY,exact TEXT UNIQUE,sketch BLOB,text BLOB,domain TEXT);CREATE TABLE bands(band BLOB,doc_id TEXT);CREATE INDEX band_lookup ON bands(band);')
  self.old_seen=[sqlite3.connect(f'file:{p}?mode=ro&immutable=1',uri=True) for p in (INITIAL/'closed_test/preparation_dedup.sqlite',M52/'closed_test/curation-dedup.sqlite',OLD/'extension/closed_test/preparation_dedup.sqlite')]
  self.oldgroups=set();self.oldtitles=set()
  for base in (INITIAL,M51,OLD/'extension'):
   m=json.loads((base/'manifest.json').read_text())
   for entry in m['splits'].values():
    db=sqlite3.connect(f'file:{base/entry["database"]["path"]}?mode=ro&immutable=1',uri=True)
    for group,title in db.execute('SELECT group_id,title FROM documents'):self.oldgroups.add(group);self.oldtitles.add(title.casefold())
    db.close()
  self.oldgroups.update('wikidata:'+q for q in json.loads((M51/'qualification/exclusions_metadata.json').read_text())['qids'])
  for p in (M52/'documents.sqlite',M52/'closed_test/documents.sqlite'):
   db=sqlite3.connect(f'file:{p}?mode=ro&immutable=1',uri=True);self.oldgroups.update(r[0] for r in db.execute('SELECT group_id FROM documents'));db.close()
  self.qids=sqlite3.connect(f'file:{INITIAL/"closed_test/preparation_dedup.sqlite"}?mode=ro&immutable=1',uri=True)
  self.db={}
  for split in ('train','validation','test'):
   relative=Path('closed_test/test.sqlite') if split=='test' else Path(split+'.sqlite');path=self.root/relative;db=sqlite3.connect(path);db.execute('PRAGMA synchronous=NORMAL');db.executescript('CREATE TABLE documents(doc_no INTEGER PRIMARY KEY,doc_id TEXT UNIQUE,domain TEXT,group_id TEXT,source_id TEXT,title TEXT,source_url TEXT,revision TEXT,token_shard TEXT,token_offset INTEGER,sequence_tokens INTEGER,text_utf8_bytes INTEGER,text_sha256 TEXT,order_key TEXT,text BLOB,metadata_json TEXT);CREATE INDEX doc_order ON documents(order_key,doc_id);');self.db[split]=(db,relative)
  dump(self.combined/'preparation_policy.json',{'train_literal_caps':TRAIN_CAP,'max_new_train_targets':self.max_new_train,'target_new_train_targets':self.target_new_train,'bucket_caps':BUCKET_CAP,'heldout_code_project_literal_cap':2000000,'split_seed':SPLIT_SEED,'source_group_roles':'Whole pinned code projects; MDN canonical locale-free slug groups; original RU author groups and PG credited-author groups; newWikiQID3%test3%validation; all old QID/title/doc groups excluded.','model_metrics_used':False})
 def budget(self):
  if time.time()-self.started>6000:raise TimeoutError('Declared M54 bulk stop6000s reserves1200s qualification')
  if self.new_train_targets>=self.target_new_train:raise TimeoutError('Model-blind600M combined target reached')
  if shutil.disk_usage(self.combined).free<100*1024**3:raise RuntimeError('100GiB free disk floor')
  if self.doc_no%50==0 and sum(p.stat().st_size for p in (ROOT/'data/m5_4').rglob('*') if p.is_file())>24*1024**3:raise RuntimeError('M54 data24GiB hard cap')
 def duplicate(self,key,text,domain):
  grams=features(text,domain);sketch=b''.join(heapq.nsmallest(64,grams));bands=self.bands(sketch);cur={sketch[i:i+8] for i in range(0,len(sketch),8)};digest=fingerprint(text,domain)
  for db in (*self.old_seen,self.work):
   if db.execute('SELECT 1 FROM seen WHERE exact=?',(digest,)).fetchone():return 'exact_old_or_new',None
   marks=','.join('?' for _ in bands)
   for (candidate,) in db.execute(f'SELECT DISTINCT doc_id FROM bands WHERE band IN ({marks}) LIMIT 64',bands):
    other,blob,kind=db.execute('SELECT sketch,text,domain FROM seen WHERE doc_id=?',(candidate,)).fetchone();a={other[i:i+8] for i in range(0,len(other),8)}
    if len(a&cur)/max(1,min(len(a),len(cur)))<.65:continue
    oldgrams=features(zlib.decompress(blob).decode(),kind)
    if len(grams&oldgrams)/max(1,len(grams|oldgrams))>=.8:return 'near_old_or_new',None
  return None,grams
 def accept(self,record,text):
  self.budget();domain=record['domain'];group=record['group'];split=record.get('role') or split_for(group);project=record.get('project',record['source_id']);bucket=record.get('bucket','code' if domain=='code' else 'education_technical')
  if group in self.oldgroups:self.rejections['old_group']+=1;return False
  if split=='train' and (self.counts[domain]>=TRAIN_CAP[domain] or self.bucket_counts[bucket]>=BUCKET_CAP[bucket]):return False
  if split!='train' and domain=='code' and self.project_counts[split,project]>=2000000:return False
  reason=private_reason(text)
  if reason:self.rejections[reason]+=1;return False
  if not 1000<=len(text)<=500000:self.rejections['doc_length']+=1;return False
  reason,grams=self.duplicate(record['id'],text,domain)
  if reason:self.rejections[reason]+=1;return False
  ids=self.tokenizer.encode(text)
  if not 512<=len(ids)<=131072:self.rejections['token_length']+=1;return False
  if split=='train' and (self.counts[domain]+len(ids)>TRAIN_CAP[domain] or self.new_train_targets+len(ids)+1>self.max_new_train or self.bucket_counts[bucket]+len(ids)+1>BUCKET_CAP[bucket]):return False
  if any(i<7 for i in ids) or self.tokenizer.decode(ids)!=text:self.rejections['literal_BPE']+=1;return False
  byte=self.lengths[np.array(ids)];raw=text.encode()
  if int(byte.sum())!=len(raw):raise ValueError('Exact ByteLevel UTF8 byte count differs')
  if self.group_splits.setdefault(group,split)!=split:raise ValueError('Related group crosses roles')
  shard=self.shard(split,domain,len(ids)+2);offset=shard['sequence_tokens'];np.array([1,*ids,2],dtype='<u2').tofile(shard['tokens_handle']);np.array([0,*byte,0],dtype='<u2').tofile(shard['bytes_handle']);shard['sequence_tokens']+=len(ids)+2;self.doc_no+=1
  order=hashlib.sha256(f'{ORDER_SEED}:{record["id"]}'.encode()).hexdigest();self.db[split][0].execute('INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(self.doc_no,record['id'],domain,group,record['source_id'],record['title'],record['source_url'],record['revision'],shard['key'],offset,len(ids)+2,len(raw),hashlib.sha256(raw).hexdigest(),order,zlib.compress(raw,1),json.dumps(record,ensure_ascii=False)))
  self.register_seen(record['id'],text,domain,grams);self.project_counts[split,project]+=len(ids)
  if split=='train':self.counts[domain]+=len(ids);self.new_train_targets+=len(ids)+1;self.bucket_counts[bucket]+=len(ids)+1;self.wiki_counts[domain]+=(len(ids)+1 if bucket=='cached_new_wikipedia' else 0)
  self.stats[split,domain].update(documents=1,literal_tokens=len(ids),supervised_targets=len(ids)+1,utf8_bytes=len(raw),characters=len(text));np.add.at(self.frequencies[('train','validation','test').index(split),('ru','en','code').index(domain)],np.array(ids),1)
  if self.doc_no%250==0:self.checkpoint();print(json.dumps({'phase':'accepted','docs':self.doc_no,'new_train_targets':self.new_train_targets,'bucket_targets':dict(self.bucket_counts),'literal_train':dict(self.counts),'elapsed_s':round(time.time()-self.started,1)}),flush=True)
  return True
 def project(self,row):
  archive=self.sources/row['key'];receipt=self.ledger['files'][row['key']];self.source_refs[row['key']]=receipt;legal={};notices=[];parsed=0;name=row['name']
  with tarfile.open(archive,'r|*') as tar:
   for item in tar:
    if not item.isfile():continue
    p='/'.join(item.name.split('/')[1:]);base=p.rsplit('/',1)[-1].upper()
    if base.startswith(('LICENSE','LICENCE','COPYING','NOTICE','COPYRIGHT')) and item.size<500000:
     raw=tar.extractfile(item).read();legal[p]=raw;target=self.root/'licenses'/name/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
  if not legal:raise ValueError('No full source license in '+name)
  with tarfile.open(archive,'r|*') as tar:
   for item in tar:
    if not item.isfile() or not 1000<=item.size<=500000:continue
    p='/'.join(item.name.split('/')[1:]);parts=p.split('/');role=row['role'];domain='code';group='project:'+row['repository'].casefold();kind='code'
    if name.startswith('mdn-'):
     locale='en-us' if name=='mdn-en' else 'ru'
     prefix='files/'+locale+'/'
     if not p.startswith(prefix) or not p.endswith('/index.md'):continue
     domain='en' if locale=='en-us' else 'ru';slug=p[len(prefix):-len('/index.md')];group='mdn:'+slug.casefold();role=None;kind='prose'
    else:
     if not p.endswith(('.c','.cc','.cpp','.h','.hpp','.py','.pyx','.go','.rs','.jl','.ts','.js','.java','.scala','.swift','.zig')):continue
     if any(q.lower() in ('vendor','third_party','third-party','thirdparty','externals','external','subprojects','testdata','data','generated','benchmarks','examples','tests','test','testing','licenses','node_modules','test_cases','test_data') for q in parts):continue
    raw=tar.extractfile(item).read()
    try:text=raw.decode('utf-8')
    except UnicodeError:self.rejections['non_utf8_source']+=1;continue
    if re.search(r'(?i)(auto.generated|automatically generated|DO NOT EDIT|generated (?:from|by|on))',text[:4000]):self.rejections['generated_source']+=1;continue
    ancestors={k:v for k,v in legal.items() if '/' not in k or p.startswith(k.rsplit('/',1)[0]+'/')};lictext='\n'.join(v.decode('utf-8','replace') for v in ancestors.values())
    spdx=re.findall(r'SPDX-License-Identifier:\s*([^\n*]+)',text[:10000]);license_=row['license']
    if any(re.search(r'(?i)(GPL|AGPL|LGPL|MPL|non.commercial|proprietary)',x) for x in spdx) or re.search(r'(?i)(GNU (?:GENERAL|LESSER)|Mozilla Public|Creative Commons Attribution.NonCommercial)',text[:10000]):self.rejections['nonpermissive_file_marker']+=1;continue
    if any(re.search(r'GNU (?:GENERAL|LESSER) PUBLIC LICENSE',v.decode('utf8','replace'),re.I) for k,v in ancestors.items() if '/' in k):self.rejections['nonpermissive_ancestor']+=1;continue
    if spdx and kind=='code':license_=' OR '.join(x.strip() for x in spdx)
    header=''
    if kind=='code':
     text,removed_legal=legal_source_body(text,Path(p).suffix.lower());header=''.join(r['text'] for r in removed_legal)
    else:
     text=prose_body(text)
     if domain=='ru' and len(re.findall('[А-Яа-яЁё]',text))<50:self.rejections['untranslated_ru']+=1;continue
    record={'id':'m54:'+name+':'+p,'domain':domain,'group':group,'project':name,'source_id':row['key'],'title':p,'revision':row['revision'],'source_url':f'https://github.com/{row["repository"]}/blob/{row["revision"]}/{p}' if name!='boost' else row['url']+'#'+p,'contributors_url':f'https://github.com/{row["repository"]}/commits/{row["revision"]}/{p}','role':role,'bucket':'code' if kind=='code' else 'education_technical','category':'code' if kind=='code' else 'technical_instruction','license':license_,'source_file_sha256':hashlib.sha256(raw).hexdigest(),'attribution':name+' project contributors; exact retained source/ancestor notices','attribution_notice':header,'removed_legal_spans':removed_legal if kind=='code' else [],'literal_body_sha256':hashlib.sha256(text.encode()).hexdigest(),'ancestor_license_paths':list(ancestors),'changes':'Leading legal comment blocks retained outside training; source directives and nonlegal code preserved in order.' if kind=='code' else 'Markup, code blocks, authors/attributes and include directives removed; remaining literal published prose retained.'}
    if self.accept(record,text):notices.append({'doc_id':record['id'],'source_path':p,'license':license_,'notices':header,'source_sha256':record['source_file_sha256'],'ancestor_licenses':list(ancestors)})
    parsed+=1
  target=self.root/'licenses'/name/'selected_file_notices.jsonl';target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in notices));self.source_processing.append({'source':row['key'],'project':name,'parsed_candidates':parsed,'accepted_documents':len(notices)});self.checkpoint();print(json.dumps({'phase':'project_complete','name':name,'accepted':len(notices),'train_literal':dict(self.counts),'elapsed_s':round(time.time()-self.started,1)}),flush=True)
 def wiki(self,language,path):
  receipt=json.loads((ROOT/'data/m5_1/sources-v1/download_ledger.json').read_text())['files'][path.name];self.source_refs[path.name]=receipt;seen=0
  with bz2.open(path,'rb') as h:
   context=ET.iterparse(h,events=('start','end'));_,root=next(context)
   for event,elem in context:
    if event!='end' or not elem.tag.endswith('}page'):continue
    seen+=1
    try:
     self.budget()
     if self.bucket_counts['cached_new_wikipedia']>=BUCKET_CAP['cached_new_wikipedia']-1000 or self.wiki_counts[language]>=40000000-1000:break
     if elem.findtext('{*}ns')!='0' or elem.find('{*}redirect') is not None:continue
     title=elem.findtext('{*}title') or '';pid=int(elem.findtext('{*}id'));qid=self.qids.execute('SELECT qid FROM page_qid WHERE language=? AND page_id=?',(language,pid)).fetchone()
     if not qid:self.rejections['missing_qid']+=1;continue
     group='wikidata:'+qid[0]
     if group in self.oldgroups or title.casefold() in self.oldtitles:self.rejections['old_wiki_group_or_title']+=1;continue
     rev=elem.find('{*}revision');raw=rev.findtext('{*}text') or ''
     if not raw or len(raw)>1000000 or private_reason(raw,wiki=True):self.rejections['wiki_private_or_raw_length']+=1;continue
     rid=rev.findtext('{*}id');text=plaintext(raw,title);record={'id':f'm54:wiki-{language}-{pid}-{rid}','domain':language,'group':group,'source_id':path.name,'title':title,'revision':rid,'revision_timestamp':rev.findtext('{*}timestamp'),'source_url':f'https://{language}.wikipedia.org/w/index.php?oldid={rid}','contributors_url':f'https://{language}.wikipedia.org/w/index.php?title='+urllib.parse.quote(title)+'&action=history','bucket':'cached_new_wikipedia','category':'encyclopedic','license':'CC-BY-SA-4.0','attribution':language+'.wikipedia.org contributors, '+title,'changes':'Same declared M51 wikitext prose extraction; no synthetic examples.'};self.accept(record,text)
    finally:elem.clear();root.clear()
  self.source_processing.append({'source':path.name,'pages_seen':seen,'train_literal':self.counts[language]});self.checkpoint()
 def finalize(self,reason):
  if sha(Path(__file__))!=self.executed_source_sha256:raise ValueError('Preparation producer changed during execution')
  self.checkpoint()
  for shard in self.open_shards.values():shard['tokens_handle'].close();shard['bytes_handle'].close()
  shards={k:{'split':s['split'],'domain':s['domain'],'sequence_tokens':s['sequence_tokens'],'tokens':ref(self.root,self.root/s['tokens_path']),'byte_counts':ref(self.root,self.root/s['bytes_path'])} for k,s in self.shards.items()};splits={}
  for split,(db,path) in self.db.items():
   db.commit();indexes={'1024':self.indexes(db,split,1024)};db.close();splits[split]={'database':ref(self.root,self.root/path),'documents':sum(self.stats[split,d]['documents'] for d in TRAIN_CAP),'literal_tokens':sum(self.stats[split,d]['literal_tokens'] for d in TRAIN_CAP),'supervised_targets':sum(self.stats[split,d]['supervised_targets'] for d in TRAIN_CAP),'indexes':indexes}
  self.work.commit();self.work.close();(self.root/'curation.sqlite').rename(self.root/'closed_test/preparation_dedup.sqlite')
  for db in self.old_seen:db.close()
  self.qids.close();np.savez_compressed(self.root/'frequencies.npz',counts=self.frequencies)
  for name in ('CC-BY-SA-4.0.html','Wikimedia-Terms.html'):shutil.copy2(ROOT/'data/m5_1/sources-v1'/name,self.root/'licenses'/name)
  statistics={s:{d:dict(self.stats[s,d]) for d in TRAIN_CAP} for s in ('train','validation','test')}
  m={'schema_version':1,'kind':VERSION,'order_seed':5150,'tokenizer':{'sha256':TOKENIZER_SHA256,'vocabulary':32768},'shards':shards,'splits':splits,'sources':self.source_refs,'statistics':statistics,'frequencies':ref(self.root,self.root/'frequencies.npz'),'source_processing':self.source_processing,'rejections':dict(self.rejections),'bucket_train_targets':dict(self.bucket_counts),'source_plan_sha256':sha(self.sources/'source_plan.json'),'prepare_source_sha256':sha(Path(__file__)),'stop_reason':reason,'elapsed_fetch_preparation_s':time.time()-self.started,'model_metrics_used':False,'privacy':'Fixed Unicode email/phone/secret/identifier and likelyWiki biography whole-document filter; no exhaustive PII guarantee; no matched values logged.','dedup':'OldM50/M51allseen+M52allcurated exact/64bottomsketch8bands/fullJaccard>=.8(max64candidates)+new crossroles; oldWiki/topic/projectgroups blocked; no all-pairs near guarantee.'};dump(self.root/'manifest.json',m)
  olddata=M53Corpus(OLD);oi=olddata.windows;ni_ref=splits['train']['indexes']['1024'];ni=np.memmap(self.root/ni_ref['path'],dtype='<i8',mode='r',shape=(ni_ref['count'],3));prefix=106688;path=self.combined/'virtual-train.windows.i64';count=0
  with path.open('wb') as h:
   for i in range(prefix):np.array([0,i,int(oi[i,2])],dtype='<i8').tofile(h);count+=1
   a=prefix;b=0
   while a<len(oi) or b<len(ni):
    for segment,quota in ((0,8),(1,8),(1,8)):
     index=a if segment==0 else b;source=oi if segment==0 else ni;end=min(index+quota,len(source))
     for i in range(index,end):np.array([segment,i,int(source[i,2])],dtype='<i8').tofile(h);count+=1
     if segment==0:a=end
     else:b=end
  combined={'schema_version':1,'kind':KIND,'tokenizer_sha256':TOKENIZER_SHA256,'old_manifest_sha256':OLD_SHA,'old_manifest':{'path':str((OLD/'manifest.json').relative_to(ROOT)),'sha256':OLD_SHA},'extension_manifest':ref(self.combined,self.root/'manifest.json'),'total_train_targets':olddata.info['total_actual_targets']+splits['train']['supervised_targets'],'old_train_targets':olddata.info['total_actual_targets'],'new_train_targets':splits['train']['supervised_targets'],'virtual_train_index':{**ref(self.combined,path),'count':count,'columns':['origin_segment','source_window_index','target_count']},'continuation_origin':{'model_targets':100000000,'source_batch_index':13335,'target_offset':5343,'batch_size':8,'preserved_full_raw_batch':13335,'preserved_prefix_windows':prefix,'post_prefix_policy':'OLD8/NEW8/NEW8; remaining internally ordered windows without replacement','cursor_kind':'m54.virtual-target-cursor.v1','exact_old_schedule_resume':False},'loader_source_sha256':sha(ROOT/'training/m54_corpus.py'),'prepare_source_sha256':sha(Path(__file__)),'source_plan_sha256':sha(self.sources/'source_plan.json'),'stop_reason':reason,'qualification':{'status':'pending_cpu_seal'}};dump(self.combined/'manifest.unqualified.json',combined);print(json.dumps({'unqualified_prepared':True,'combined_train_targets':combined['total_train_targets'],'new_train_targets':combined['new_train_targets'],'elapsed_s':time.time()-self.started}),flush=True)


# Leading legal comments are removed before the first BPE pass, never generic
# preprocessor lines. Exact removed spans/full-sourceSHA remain in provenance.
LEGAL=re.compile(r'(?i)(copyright|SPDX-License-Identifier|license|permission is hereby|all rights reserved|distributed under|public domain)')
def legal_source_body(text,suffix):
 python=suffix in ('.py','.pyx');i=0;out=[];removed=[]
 while i<len(text):
  space=re.match(r'\s*',text[i:]).group();out.append(space);i+=len(space)
  if i>=len(text):break
  if text.startswith('/*',i):
   end=text.find('*/',i+2)
   if end<0:out.append(text[i:]);break
   end+=2
  elif text.startswith('//',i) or python and text.startswith('#',i):
   marker='#' if python else '//';end=i
   for line in text[i:].splitlines(keepends=True):
    if not line.lstrip().startswith(marker):break
    end+=len(line)
  else:out.append(text[i:]);break
  block=text[i:end]
  if LEGAL.search(block):
   removed.append({'start_character':i,'end_character':end,'text':block})
   # Source directives survive even when adjacent to a copyright block.
   out.extend(line for line in block.splitlines(keepends=True) if re.match(r'\s*(?:\#!|\#.*coding[:=]|//go:|//\s*\+build|//\s*swift-tools-version:)',line))
  else:out.append(block)
  i=end
 return ''.join(out),removed


def prose_body(text):
 lines=text.splitlines();start=0
 if lines and lines[0].strip() in ('---','+++'):
  delimiter=lines[0].strip();end=next((i for i in range(1,min(100,len(lines))) if lines[i].strip()==delimiter),None)
  if end is not None and any(re.match(r'\s*[A-Za-z_][A-Za-z0-9_-]*\s*:',v) for v in lines[1:end]):start=end+1
 text='\n'.join(lines[start:]);text=re.sub(r'\{\{[^{}]*\}\}','',text)
 return clean_prose('\n'.join(v for v in text.splitlines() if v.strip() not in ('---','+++')))


def chunks(text,maximum=180000):
 """Lossless nonoverlapping paragraph-sized source slices, never cross books."""
 begin=0
 while begin<len(text):
  end=min(begin+maximum,len(text))
  if end<len(text):
   boundary=text.rfind('\n\n',begin+maximum//2,end)
   if boundary>begin:end=boundary+2
  yield begin,end,text[begin:end];begin=end


def strip_gutenberg(text):
 start=re.search(r'(?im)^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',text)
 end=re.search(r'(?im)^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*',text)
 if not start or not end or end.start()<=start.end():return None,None
 return text[start.end():end.start()],text[:start.end()]+text[end.start():]


def edition_evidence(body):
 """Explicit front-matter copyright/imprint evidence, not arbitrary story years."""
 front=body[:20000]
 for statement in re.findall(r'(?im)^.{0,30}copyright(?:ed)?[^\n]{0,160}',front):
  if any(int(y)>1920 for y in re.findall(r'(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)',statement)):return []
 patterns=[r'(?im)^.{0,30}copyright(?:ed)?[^\n]{0,160}',r'(?im)^\s*(?:first |second |third |revised |new )?edition[^\n]{0,120}',r'(?im)^\s*(?:London|New York|Boston|Edinburgh|Москва|Санкт-Петербург|Санктпетербург)[^\n]{0,100}']
 evidence=[]
 for pattern in patterns:
  for m in re.finditer(pattern,front):
   years=[int(x) for x in re.findall(r'(?<!\d)(1[6-8]\d\d|19[01]\d|1920)(?!\d)',m.group())]
   if years:evidence.append({'frontmatter_character_start':m.start(),'statement':m.group(),'years':years})
 return evidence


def add_books(builder):
 path=builder.sources/'book_sources.json'
 if not path.exists():return
 manifest=json.loads(path.read_text());builder.ledger=json.loads((builder.sources/'download_ledger.json').read_text())
 if not hasattr(builder,'book_groups'):builder.book_groups=book_author_groups(builder);builder.seenbookworks=set();builder.processed_books=set()
 seenworks=builder.seenbookworks
 builder.source_refs['rdf-files.tar.bz2']=builder.ledger['files']['rdf-files.tar.bz2']
 for source in manifest['records']:
  if source['key'] in builder.processed_books:continue
  builder.processed_books.add(source['key']);author_group=builder.book_groups.get(source['id'],{})
  if not author_group or author_group.get('rejected_role_conflict'):builder.rejections['book_author_alias_role_conflict']+=1;continue
  if builder.bucket_counts['narrative']>=BUCKET_CAP['narrative']-1000:break
  builder.budget();p=builder.sources/source['key'];raw=p.read_bytes()
  if hashlib.sha256(raw).hexdigest()!=source['source']['sha256']:raise ValueError('Book sourceSHA differs')
  try:body,legal=strip_gutenberg(raw.decode('utf-8-sig'))
  except UnicodeError:builder.rejections['book_utf8']+=1;continue
  if body is None:builder.rejections['book_header_footer_unrecognized']+=1;continue
  evidence=edition_evidence(body)
  if not evidence:builder.rejections['book_unverified_old_edition']+=1;continue
  # Distinct publisher IDs/editions of one normalized title are not quota fillers.
  title=re.sub(r'\W+',' ',source['title'].split('\n')[0].casefold()).strip();work=author_group['group']+':'+title
  if work in seenworks:builder.rejections['book_repeated_work']+=1;continue
  seenworks.add(work);builder.source_refs[source['key']]=source['source']
  for index,(begin,end,part) in enumerate(chunks(body)):
   record={'id':f'm54:pg:{source["id"]}:part{index}','domain':source['domain'],'group':author_group['group'],'project':'ProjectGutenberg','bucket':'narrative','category':'narrative_essay','source_id':source['key'],'title':source['title']+f' [source slice{index}]','source_url':f'https://www.gutenberg.org/ebooks/{source["id"]}','revision':source['source']['sha256'],'role':author_group['role'],'license':'LicenseRef-PD-US-vetted-old-authors','publisher_rights':source['publisher_rights'],'creative_agents':source['creative_agents'],'original_creator_keys':author_group['original_creator_keys'],'old_edition_evidence':evidence,'jurisdiction_scope':source['jurisdiction_scope'],'source_file_sha256':source['source']['sha256'],'source_character_slice':[begin,end],'source_text_parts_nonoverlapping':True,'attribution':'Publisher bibliographic record and all credited authors/translators retained','attribution_notice':legal,'RDF_catalog_key':source['RDF_catalog_key'],'RDF_record_sha256':source['publisher_rdf_sha256'],'changes':'Publisher legal header/footer retained outside training; remaining published text sliced without overlap at paragraph boundaries; no synthetic rewrite.'}
   builder.accept(record,part)
 builder.source_processing.append({'source':'ProjectGutenberg','complete_books_available':len(manifest['records']),'distinct_old_edition_qualified_works':len(seenworks),'narrative_train_targets':builder.bucket_counts['narrative']});builder.checkpoint()

# Fixed original-Russian works and original-publication years. The publisher
# root must additionally expose explicit public-domain markup; translators,
# modern commentary, ambiguous whole-volume transclusions are not licensed by
# this list. Full pinned dump/page revisions and root metadata are retained.
RU_WORKS=[
 ('Война и мир','Толстой',1910,1869,'train'),('Анна Каренина','Толстой',1910,1878,'train'),('Воскресение','Толстой',1910,1899,'train'),('Детство','Толстой',1910,1852,'train'),('Казаки','Толстой',1910,1863,'train'),
 ('Преступление и наказание','Достоевский',1881,1866,'train'),('Идиот','Достоевский',1881,1869,'train'),('Бесы','Достоевский',1881,1872,'train'),('Братья Карамазовы','Достоевский',1881,1880,'train'),('Записки из подполья','Достоевский',1881,1864,'train'),
 ('Отцы и дети','Тургенев',1883,1862,'train'),('Дворянское гнездо','Тургенев',1883,1859,'train'),('Накануне','Тургенев',1883,1860,'train'),('Дым','Тургенев',1883,1867,'train'),('Новь','Тургенев',1883,1877,'train'),('Записки охотника','Тургенев',1883,1852,'train'),
 ('Господа Головлевы','Салтыков-Щедрин',1889,1880,'train'),('История одного города','Салтыков-Щедрин',1889,1870,'train'),('Пошехонская старина','Салтыков-Щедрин',1889,1889,'train'),('Вишнёвый сад','Чехов',1904,1904,'train'),('Три сестры','Чехов',1904,1901,'train'),
 ('Мёртвые души','Гоголь',1852,1842,'validation'),('Тарас Бульба','Гоголь',1852,1835,'validation'),('Вечера на хуторе близ Диканьки','Гоголь',1852,1831,'validation'),('Обломов','Гончаров',1891,1859,'validation'),('Фрегат «Паллада»','Гончаров',1891,1858,'validation'),
 ('Евгений Онегин','Пушкин',1837,1833,'test'),('Дубровский','Пушкин',1837,1841,'test'),('Капитанская дочка','Пушкин',1837,1836,'test'),('Соборяне','Лесков',1895,1872,'test'),('Очарованный странник','Лесков',1895,1873,'test'),('Гроза','Островский',1886,1859,'test')]
def normalized_title(s):return re.sub(r'\s+',' ',s.replace('_',' ').replace('ё','е').casefold()).strip()
def work_for_title(title):
 n=normalized_title(title)
 for work in sorted(RU_WORKS,key=lambda r:-len(r[0])):
  w=normalized_title(work[0])
  if n==w or n.startswith(w+' (') or n.startswith(w+'/'):return work
 return None
RIGHTS_METADATA_CAP=32*1024**2

def rendered_pd_assertion(raw_html):
 """Require a work-specific PD notice, never the generic CC-BY-SA footer."""
 s=raw_html.decode('utf-8',errors='strict')
 return bool(re.search(r'PD-old-(?:70|100)|Это произведение перешло в',s))

def captured_root_rights(builder,title,pid,rid,raw):
 import urllib.request
 directory=builder.root/'licenses/ruwikisource-rendered-rights';directory.mkdir(parents=True,exist_ok=True);ledgerpath=directory/'metadata_ledger.json'
 probe=ROOT/'docs/evidence/m5_4/rights_probe.json';initial=json.loads(probe.read_text())['payload_bytes'] if probe.exists() else 0
 ledger=json.loads(ledgerpath.read_text()) if ledgerpath.exists() else {'kind':'alice.m54.rendered-work-rights-metadata.v1','payload_bytes':initial,'initial_probe_payload_bytes':initial,'hard_metadata_cap_bytes':RIGHTS_METADATA_CAP,'records':{},'failed_requests':[],'historical_rendering_byte_identity_claimed':False}
 key=str(rid);url='https://ru.wikisource.org/w/index.php?oldid='+key
 if key in ledger['records']:
  record=ledger['records'][key];body=(directory/record['file']).read_bytes()
  if hashlib.sha256(body).hexdigest()!=record['sha256']:raise ValueError('Captured rights-responseSHA differs')
 else:
  builder.budget();limit=min(512000,RIGHTS_METADATA_CAP-ledger['payload_bytes'])
  if limit<=0:raise RuntimeError('Declared small rights-metadata cap reached')
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AliceM54Corpus/1.0 (pinned publisher rights verification)'}),timeout=20) as response:body=response.read(limit)
  except Exception as e:
   ledger['failed_requests'].append({'revision':rid,'type':type(e).__name__});dump(ledgerpath,ledger);return None
  ledger['payload_bytes']+=len(body)
  record={'url':url,'request_oldid':rid,'raw_XML_page_id':pid,'raw_XML_revision':rid,'raw_XML_root_sha256':hashlib.sha256(raw.encode()).hexdigest(),'file':key+'.html','bytes':len(body),'sha256':hashlib.sha256(body).hexdigest(),'captured_unix':time.time(),'explicit_work_PD':len(body)<limit and rendered_pd_assertion(body),'template_names_in_XML':re.findall(r'\{\{\s*([^|}\n]+)',raw)[:50],'rendering_scope':'Captured publisher response for pinned oldid; transcluded templates may be current. This is observable captured permission assertion, not byte-identical historical rendering.'}
  (directory/record['file']).write_bytes(body);ledger['records'][key]=record;dump(ledgerpath,ledger)
 return record if record['explicit_work_PD'] else None


def add_wikisource(builder):
 row=next(r for r in builder.plan['sources'] if r['name']=='ruwikisource');path=builder.sources/row['key'];builder.ledger=json.loads((builder.sources/'download_ledger.json').read_text());receipt=builder.ledger['files'][row['key']]
 if not receipt.get('complete') or sha(path)!=receipt['sha256']:raise ValueError('Wikisource full blob differs')
 builder.source_refs[row['key']]=receipt;cache=sqlite3.connect(builder.root/'wikisource-candidates.sqlite');cache.executescript('CREATE TABLE main(title TEXT,pageid TEXT,revid TEXT,work TEXT,raw BLOB);CREATE TABLE proof(source_index TEXT,number INTEGER,pageid TEXT,revid TEXT,raw BLOB,PRIMARY KEY(source_index,number));');author_names=tuple(normalized_title(w[1]) for w in RU_WORKS);seen=0
 with bz2.open(path,'rb') as h:
  context=ET.iterparse(h,events=('start','end'));_,root=next(context)
  for event,elem in context:
   if event!='end' or not elem.tag.endswith('}page'):continue
   try:
    seen+=1
    if seen%10000==0:builder.budget();cache.commit()
    ns=elem.findtext('{*}ns');title=elem.findtext('{*}title') or '';rev=elem.find('{*}revision')
    if rev is None:continue
    pid=elem.findtext('{*}id');rid=rev.findtext('{*}id');raw=rev.findtext('{*}text') or ''
    if ns=='0':
     work=work_for_title(title)
     if work and len(raw)<1000000:cache.execute('INSERT INTO main VALUES(?,?,?,?,?)',(title,pid,rid,work[0],zlib.compress(raw.encode(),1)))
    elif ns in ('104','106') and any(a in normalized_title(title) for a in author_names):
     m=re.match(r'[^:]+:(.+)/(\d+)$',title)
     if m and len(raw)<100000:cache.execute('INSERT OR IGNORE INTO proof VALUES(?,?,?,?,?)',(normalized_title(m[1]),int(m[2]),pid,rid,zlib.compress(raw.encode(),1)))
   finally:elem.clear();root.clear()
 cache.commit();approved={};ranges={};direct=[];roots={}
 for title,pid,rid,workname,blob in cache.execute('SELECT * FROM main ORDER BY title'):
  if '/' in title:continue
  if workname not in roots or len(title)<len(roots[workname][0]):roots[workname]=(title,pid,rid,blob)
 for workname,(title,pid,rid,blob) in roots.items():
  raw=zlib.decompress(blob).decode();work=next(w for w in RU_WORKS if w[0]==workname);captured=captured_root_rights(builder,title,pid,rid,raw)
  if not captured:continue
  approved[workname]={'title':title,'page_id':pid,'revision':rid,'raw_root_sha256':hashlib.sha256(raw.encode()).hexdigest(),'publisher_PD_markup':True,'captured_rendered_rights':captured,'raw_root_metadata':raw[:30000],'author':work[1],'author_death':work[2],'original_publication':work[3],'role':work[4],'work_body_scope':'Only original-work direct body or explicitly transcluded source-page intervals. Reference/annotation/noinclude elements, tables and editorial indexes are removed, with no claim of a new grant for modern editorial notes.'}
 for title,pid,rid,workname,blob in cache.execute('SELECT * FROM main ORDER BY title'):
  if workname not in approved:continue
  canonical=approved[workname]['title']
  if title!=canonical and not title.startswith(canonical+'/'):continue
  raw=zlib.decompress(blob).decode();found=False
  for m in re.finditer(r'<pages\b([^>]+)/?>',raw,re.I):
   attrs=dict(re.findall(r'(\w+)\s*=\s*[\"\']([^\"\']*)[\"\']',m.group(1)));idx=attrs.get('index');lo=attrs.get('from','');hi=attrs.get('to','')
   if idx and lo.isdigit() and hi.isdigit() and int(lo)<=int(hi):ranges.setdefault(normalized_title(idx),[]).append((int(lo),int(hi),workname));found=True
  if not found:
   text=plaintext(raw,title)
   if len(text)>=1000:direct.append((workname,title,pid,rid,hashlib.sha256(raw.encode()).hexdigest(),text))
 def write(workname,text,provenance,label):
  data=approved[workname];group='ru-author:'+data['author'];base={'domain':'ru','group':group,'project':'Wikisource-original-Russian','bucket':'narrative','category':'narrative_original_russian','source_id':row['key'],'revision':data['revision'],'role':data['role'],'license':'LicenseRef-PD-old-RU-life70','publisher_public_domain_assertion':data,'jurisdiction_scope':'Publisher explicit public-domain assertion for Russia and life+70-or-less jurisdictions; old original Russian work; no blanket worldwide claim.','attribution':data['author']+'; Wikisource contributors and exact revision history','attribution_notice':data['raw_root_metadata'],'source_url':'https://ru.wikisource.org/w/index.php?oldid='+str(data['revision']),'source_file_sha256':receipt['sha256'],'source_pages':provenance,'changes':'Publisher wikitext/Proofread body extraction with templates/reference/layout removal; source slices do not overlap; no generated rewrite.'}
  for j,(begin,end,part) in enumerate(chunks(text)):
   builder.accept({**base,'id':'m54:ruwikisource:'+hashlib.sha256((workname+'\0'+label+'\0'+str(j)).encode()).hexdigest(),'title':workname+':'+label+f':slice{j}','source_character_slice':[begin,end]},part)

 # Every selected physical source page is consumed at most once. Overlapping
 # modern editions are not quota fillers; source page intervals are explicit.
 grouped={};page_meta={}
 for idx,number,pid,rid,blob in cache.execute('SELECT * FROM proof ORDER BY source_index,number'):
  candidates=sorted({w for lo,hi,w in ranges.get(idx,[]) if lo<=number<=hi})
  if not candidates:continue
  workname=candidates[0];raw=zlib.decompress(blob).decode();raw=re.sub(r'<noinclude>.*?</noinclude>','',raw,flags=re.S|re.I);text=plaintext(raw,idx+'/'+str(number))
  if not text.strip():continue
  grouped.setdefault(workname,[]).append(text);page_meta.setdefault(workname,[]).append({'source_index':idx,'number':number,'id':pid,'revision':rid,'raw_sha256':hashlib.sha256(zlib.decompress(blob)).hexdigest()})
 for workname,parts in grouped.items():write(workname,'\n\n'.join(parts),page_meta[workname],'proofread')
 for workname,title,pid,rid,rawsha,text in direct:
  if workname not in grouped:write(workname,text,[{'title':title,'id':pid,'revision':rid,'raw_sha256':rawsha}],'direct:'+pid)
 builder.source_processing.append({'source':row['key'],'pages_scanned':seen,'approved_original_works':len(approved),'approved_source_roots':{k:{x:v for x,v in m.items() if x!='raw_root_metadata'} for k,m in approved.items()},'proofread_work_count':len(grouped),'narrative_train_targets':builder.bucket_counts['narrative'],'rights_missing_work_shortfall':len(RU_WORKS)-len(approved)});cache.close();(builder.root/'wikisource-candidates.sqlite').unlink();builder.checkpoint()

def book_author_groups(builder):
 """Original-author connected components, independent of translator/edition."""
 from scripts.fetch_m54_books import NS,ATTR,eligible_metadata
 aliases={'tolstoy':'Толстой','tolstoi':'Толстой','dostoyevsky':'Достоевский','dostoevsky':'Достоевский','turgenev':'Тургенев','turgeneff':'Тургенев','chekhov':'Чехов','tchekhov':'Чехов','saltykov':'Салтыков-Щедрин','gogol':'Гоголь','goncharov':'Гончаров','gontcharov':'Гончаров','pushkin':'Пушкин','poushkin':'Пушкин','leskov':'Лесков','ostrovsky':'Островский'}
 aliases.update({w[1].casefold():w[1] for w in RU_WORKS});parents={};bookkeys={}
 def find(x):
  parents.setdefault(x,x)
  while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
  return x
 def join(a,b):
  a,b=find(a),find(b)
  if a!=b:parents[max(a,b)]=min(a,b)
 with tarfile.open(builder.sources/'rdf-files.tar.bz2','r|bz2') as t:
  for item in t:
   if not item.isfile() or not item.name.endswith('.rdf') or item.size>1000000:continue
   raw=t.extractfile(item).read();meta=eligible_metadata(raw)
   if meta is None:continue
   root=ET.fromstring(raw);book=root.find('pg:ebook',NS);keys=[]
   for creator in book.findall('dc:creator/pg:agent',NS):
    name=(creator.findtext('pg:name',namespaces=NS) or '').casefold();key=next(('ru-author:'+v for k,v in aliases.items() if k in name),creator.attrib[ATTR]);keys.append(key);find(key)
   if not keys:continue
   for key in keys[1:]:join(keys[0],key)
   bookkeys[meta['id']]=keys
 roles={}
 for work in RU_WORKS:roles['ru-author:'+work[1]]=work[4]
 groups={}
 for ident,keys in bookkeys.items():
  component=find(keys[0]);connected=[k for k in parents if find(k)==component];explicit={roles[k] for k in connected if k in roles}
  if len(explicit)>1:groups[ident]={'rejected_role_conflict':True};continue
  ru=sorted(k for k in connected if k.startswith('ru-author:'));group=ru[0] if ru else 'pg-author-component:'+hashlib.sha256(component.encode()).hexdigest()[:24]
  groups[ident]={'group':group,'role':next(iter(explicit)) if explicit else None,'original_creator_keys':keys}
 path=builder.root/'licenses/pg_original_author_groups.json';dump(path,{'kind':'alice.m54.original-author-components.v1','groups':groups,'all_editions_translators_same_original_author_group':True,'RDF_source_sha256':sha(builder.sources/'rdf-files.tar.bz2'),'model_metrics_used':False});return groups


def main():
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=ROOT/'data/m5_4/corpus-v2-unqualified');p.add_argument('--sources',type=Path,default=ROOT/'data/m5_4/sources-v1');a=p.parse_args();b=Builder(a.output_dir,a.sources);reason='Finite declared source list exhausted'
 try:
  rows=[r for r in b.plan['sources'] if 'repository' in r];rows.sort(key=lambda r:0 if r['role'] in ('validation','test') else 1 if r['name'].startswith('mdn') else 2)
  for r in rows:b.project(r)
  add_wikisource(b)
  # Cached whole publisher blobs are read-only, with all old QID groups removed.
  for language in ('ru','en'):
   for path in sorted((ROOT/'data/m5_1/sources-v1').glob(language+'wiki-*-pages-articles-multistream*.bz2')):
    if b.bucket_counts['cached_new_wikipedia']>=BUCKET_CAP['cached_new_wikipedia']-1000:break
    b.wiki(language,path)
  while True:
   bookpath=b.sources/'book_sources.json'
   if bookpath.exists():
    add_books(b)
    if json.loads(bookpath.read_text()).get('complete'):break
   b.budget();time.sleep(2)
 except TimeoutError as e:reason=str(e)
 except BaseException as e:
  dump(b.combined/'preparation_failure.json',{'type':type(e).__name__,'message':str(e),'elapsed_s':time.time()-b.started,'model_metrics_used':False});raise
 b.finalize(reason)
if __name__=='__main__':main()
