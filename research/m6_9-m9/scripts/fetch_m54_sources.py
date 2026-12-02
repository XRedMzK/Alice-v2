"""Bounded M5.4 publisher snapshots; all new files, no model downloads.

The first bulk payload starts the single7200s data clock. Every response byte,
including metadata/errors, counts against the frozen8GiB ceiling. Sources are
complete blobs with retained hashes; incomplete bytes never enter preparation.
"""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DEFAULT=ROOT/'data/m5_4/sources-v1'
CAP=8*1024**3;DISK=24*1024**3;WALL=7200;BULK=6000;UA='AliceM54Corpus/1.0 (bounded source research; no site crawling)'
REPOS=[
 ('mdn-en','mdn/content','heads/main',None,'CC-BY-SA-2.5','prose'),
 ('mdn-translated','mdn/translated-content','heads/main',None,'CC-BY-SA-2.5','prose'),
 ('rust','rust-lang/rust','tags/1.82.0','train','MIT OR Apache-2.0','code'),
 ('pytorch','pytorch/pytorch','tags/v2.5.0','train','BSD-3-Clause','code'),
 ('julia','JuliaLang/julia','tags/v1.11.1','train','MIT','code'),
 ('pandas','pandas-dev/pandas','tags/v2.2.3','train','BSD-3-Clause','code'),
 ('sklearn','scikit-learn/scikit-learn','tags/1.5.2','train','BSD-3-Clause','code'),
 ('opencv','opencv/opencv','tags/4.10.0','train','Apache-2.0','code'),
 ('typescript','microsoft/TypeScript','tags/v5.6.3','train','Apache-2.0','code'),
 ('swift','swiftlang/swift','tags/swift-6.0.1-RELEASE','train','Apache-2.0 WITH Swift-exception','code'),
 ('spark','apache/spark','tags/v3.5.3','train','Apache-2.0','code'),
 ('requests','psf/requests','tags/v2.32.3','validation','Apache-2.0','code'),
 ('rapidjson','Tencent/rapidjson','tags/v1.1.0','validation','MIT','code'),
 ('cmark','commonmark/cmark','tags/0.31.1','validation','BSD-2-Clause','code'),
 ('abseil','abseil/abseil-cpp','tags/20240722.0','validation','Apache-2.0','code'),
 ('duckdb','duckdb/duckdb','tags/v1.1.2','test','MIT','code'),
 ('trio','python-trio/trio','tags/v0.27.0','test','MIT OR Apache-2.0','code'),
 ('re2','google/re2','tags/2024-07-02','test','BSD-3-Clause','code'),
 ('zig','ziglang/zig','tags/0.13.0','test','MIT','code')]

def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+'\n');q.replace(p)
def sha(p):
 with Path(p).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
class Fetcher:
 def __init__(self,root=DEFAULT):
  self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.path=self.root/'download_ledger.json';probe=ROOT/'docs/evidence/m5_4/source_metadata_probe.json';initial=json.loads(probe.read_text())['network_payload_bytes'] if probe.exists() else 0
  self.state=json.loads(self.path.read_text()) if self.path.exists() else {'schema_version':1,'kind':'alice.m54.source-ledger.v1','payload_bytes':initial,'preliminary_metadata_bytes':initial,'first_bulk_unix':None,'network_cap_bytes':CAP,'data_cap_bytes':DISK,'hard_deadline_s':WALL,'bulk_stop_s':BULK,'files':{},'failures':[]}
  code=Path(__file__).read_bytes();digest=hashlib.sha256(code).hexdigest();snap=ROOT/'docs/evidence/m5_4/fetch_sources'/f'{digest}.py';snap.parent.mkdir(parents=True,exist_ok=True)
  if not snap.exists():snap.write_bytes(code)
  self.state.setdefault('subsequent_executed_source_snapshots',{})[digest]={'path':str(snap.relative_to(ROOT)),'observed_before_requests_unix':time.time()};dump(self.path,self.state)
 def guard(self,bulk=True):
  start=self.state['first_bulk_unix']
  if start is not None and time.time()-start> (BULK if bulk else WALL):raise TimeoutError('Frozen M54 data clock expired; reserve qualification1200s')
  if self.state['payload_bytes']>=CAP:raise RuntimeError('Frozen M54 network cap8GiB')
  if shutil.disk_usage(self.root).free<100*1024**3:raise RuntimeError('100GiB free disk floor')
  if sum(p.stat().st_size for p in self.root.parent.rglob('*') if p.is_file())>=DISK:raise RuntimeError('Frozen M54 additional data24GiB cap')
 def body(self,url,limit=2*1024**2):
  self.guard();limit=min(limit,CAP-self.state['payload_bytes']);req=urllib.request.Request(url,headers={'User-Agent':UA})
  with urllib.request.urlopen(req,timeout=45) as r:raw=r.read(limit);self.state['payload_bytes']+=len(raw);dump(self.path,self.state)
  if len(raw)>=limit:raise RuntimeError('Bounded metadata response reached maximum; do not overshoot budget')
  return raw
 def resolve(self,repo,ref):
  x=json.loads(self.body(f'https://api.github.com/repos/{repo}/git/ref/{ref}'))['object']
  while x['type']=='tag':x=json.loads(self.body(x['url']))['object']
  if x['type']!='commit':raise ValueError('Source is not pinned to a commit')
  return x['sha']
 def file(self,key,url,publisher_sha1=None,limit=None):
  self.guard();p=self.root/key;old=self.state['files'].get(key)
  if old and old.get('complete'):
   if sha(p)!=old['sha256']:raise ValueError('Retained source hash differs')
   return old
  if self.state['first_bulk_unix'] is None:self.state['first_bulk_unix']=time.time();dump(self.path,self.state)
  p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial');offset=q.stat().st_size if q.exists() else 0;headers={'User-Agent':UA}
  if offset:headers['Range']=f'bytes={offset}-'
  try:r=urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60)
  except Exception as e:self.state['failures'].append({'url':url,'type':type(e).__name__,'unix':time.time()});dump(self.path,self.state);raise
  if offset and r.status!=206:r.close();raise ValueError('Publisher did not honor source resume range; retained partial left intact')
  digest=hashlib.sha256();s1=hashlib.sha1()
  if offset:
   with q.open('rb') as h:
    while chunk:=h.read(1024**2):digest.update(chunk);s1.update(chunk)
  last=offset
  with r,q.open('ab' if offset else 'wb') as h:
   while True:
    self.guard();allow=min(1024**2,CAP-self.state['payload_bytes'])
    if limit is not None:allow=min(allow,limit-offset)
    if allow<=0:raise RuntimeError('Declared network/source limit exhausted')
    chunk=r.read(allow)
    if not chunk:break
    self.state['payload_bytes']+=len(chunk);offset+=len(chunk);digest.update(chunk);s1.update(chunk);h.write(chunk)
    self.state['files'][key]={'url':url,'complete':False,'bytes':offset}
    if offset-last>=16*1024**2:h.flush();dump(self.path,self.state);last=offset
   h.flush();os.fsync(h.fileno())
  if publisher_sha1 and s1.hexdigest()!=publisher_sha1:raise ValueError('Official source SHA1 mismatch')
  q.replace(p);receipt={'url':url,'path':str(p.relative_to(ROOT)),'bytes':offset,'sha256':digest.hexdigest(),'sha1':s1.hexdigest(),'publisher_sha1':publisher_sha1,'complete':True,'completed_unix':time.time()};self.state['files'][key]=receipt;dump(self.path,self.state);print(json.dumps({'source':key,'bytes':offset,'payload_bytes':self.state['payload_bytes'],'elapsed_s':round(time.time()-self.state['first_bulk_unix'],1)}),flush=True);return receipt

def plan(f):
 path=f.root/'source_plan.json'
 if path.exists():return json.loads(path.read_text())
 rows=[]
 for name,repo,ref,role,license_,kind in REPOS:
  try:revision=f.resolve(repo,ref)
  except urllib.error.HTTPError as e:
   if e.code!=404:raise
   raise ValueError('Pinned declared source ref unavailable: '+repo+'/'+ref) from e
  rows.append({'name':name,'repository':repo,'ref':ref,'revision':revision,'role':role,'license':license_,'kind':kind,'key':f'{name}-{revision}.tar.gz','url':f'https://codeload.github.com/{repo}/tar.gz/{revision}'})
 probe=json.loads((ROOT/'docs/evidence/m5_4/source_metadata_probe.json').read_text());w=next(r for r in probe['rows'] if r['name']=='ruwikisource-status')['jobs']['articlesdump']['files'];key,meta=next(iter(w.items()));rows.append({'name':'ruwikisource','revision':'20261001','kind':'russian-public-domain-curation','key':key,'url':'https://dumps.wikimedia.org'+meta['url'],'publisher_sha1':meta['sha1'],'expected_bytes':meta['size']})
 rows.append({'name':'pg-catalog','kind':'public-domain-metadata','key':'pg_catalog.csv.gz','url':'https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz'})
 value={'kind':'alice.m54.publisher-source-plan.v1','created_unix':time.time(),'network_cap_bytes':CAP,'data_cap_bytes':DISK,'hard_fetch_preparation_s':WALL,'bulk_stop_s':BULK,'combined_target':600000000,'combined_hard_target_cap':650000000,'old_train_targets':238623371,'new_bucket_caps':{'narrative':180000000,'code':120000000,'education_technical':40000000,'cached_new_wikipedia':80000000},'new_non_wikipedia_goal_fraction':.60,'split_seed':5450,'source_refs_resolved_before_bulk':True,'sources':rows,'book_policy':'PG is public-domain-US, not blanket global license. Per-book header/RDF author+translator/edition metadata retained; only vetted deceased authors/credited translators and old original editions; unknown rights rejected. Source headers/licenses retained outside literal text. Author/work aliases grouped across languages and editions.','license_policy':'Full pinned root/ancestor/per-file notices retained; thirdparty/vendor/generated/nonpermissive or unresolved overrides excluded. Prose and code license scopes separate; quoted SPDX examples never grant rights.','old_data_readonly':True,'model_metrics_used':False};dump(path,value);dump(ROOT/'docs/evidence/m5_4/corpus_source_plan.json',value);return value

def main():
 p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,default=DEFAULT);p.add_argument('--phase',choices=('core','catalog','repositories','wikisource'),default='core');a=p.parse_args();f=Fetcher(a.sources);s=plan(f)
 rows=s['sources'];selected=[r for r in rows if a.phase=='core' or a.phase=='catalog' and r['name']=='pg-catalog' or a.phase=='repositories' and 'repository' in r or a.phase=='wikisource' and r['name']=='ruwikisource']
 # Catalog and heldout projects first; start data clock now, not during planning.
 selected.sort(key=lambda r:0 if r['name']=='pg-catalog' else 1 if r.get('role') in ('validation','test') else 2 if r['name'].startswith('mdn') else 3 if r['name']=='ruwikisource' else 4)
 for r in selected:f.file(r['key'],r['url'],r.get('publisher_sha1'))
 print(json.dumps({'phase_complete':a.phase,'first_bulk_unix':f.state['first_bulk_unix'],'payload_bytes':f.state['payload_bytes']}),flush=True)
if __name__=='__main__':main()
