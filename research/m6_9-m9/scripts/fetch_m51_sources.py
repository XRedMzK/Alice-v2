"""Bounded, resumable official-source downloads for M5.1 (no model weights)."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
BUDGET=3*1024**3
AGENT='AliceM51Corpus/1.0 (bounded local research; https://www.mediawiki.org/wiki/API:Etiquette)'


def dump(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');temporary.replace(path)


def metadata(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':AGENT}),timeout=45) as response:return json.load(response)


def resolve_llvm():
    item=metadata('https://api.github.com/repos/llvm/llvm-project/git/ref/tags/llvmorg-13.0.0')['object']
    if item['type']=='tag':item=metadata(item['url'])['object']
    if item['type']!='commit':raise ValueError('LLVM release tag is not a commit')
    return item['sha']


class Downloader:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);os.chmod(self.root,0o700)
        self.path=self.root/'download_ledger.json';self.lock=threading.Lock()
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {'schema_version':1,'network_payload_bytes':0,'cap_bytes':BUDGET,'started_unix':time.time(),'files':{}}
        self.started=self.state['started_unix'];self.download_started=time.time();self.reserved_payload=0
    def checkpoint(self):dump(self.path,self.state)
    def budget(self):
        if time.time()-self.started>2700:raise RuntimeError('45-minute bounded corpus deadline reached')
        if shutil.disk_usage(self.root).free<100*1024**3:raise RuntimeError('100GiB free-disk floor')
    def fetch(self,key,url,*,size=None,publisher_sha1=None,publisher_md5=None,purpose=None):
        target=self.root/key
        with self.lock:
            old=self.state['files'].get(key,{})
            if old.get('complete'):
                if not target.is_file() or target.stat().st_size!=old['size_bytes']:raise ValueError('Completed source missing/changed')
                with target.open('rb') as previous:
                    if hashlib.file_digest(previous,'sha256').hexdigest()!=old['sha256']:raise ValueError('Completed sourceSHA256 changed')
                return old
        self.budget();partial=target.with_suffix(target.suffix+'.partial');offset=partial.stat().st_size if partial.exists() else 0
        for attempt in range(3):
            try:
                headers={'User-Agent':AGENT}
                if offset:headers['Range']=f'bytes={offset}-'
                response=urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60)
                if offset and response.status!=206:
                    response.close();partial.unlink();offset=0;continue
                hashes={'sha256':hashlib.sha256(),'sha1':hashlib.sha1(),'md5':hashlib.md5()}
                if offset:
                    with partial.open('rb') as previous:
                        while chunk:=previous.read(1024**2):
                            for h in hashes.values():h.update(chunk)
                mode='ab' if offset else 'wb';last_checkpoint=offset
                with response,partial.open(mode) as output:
                    while True:
                        if size is not None and offset==size:break
                        self.budget()
                        with self.lock:
                            remaining=BUDGET-self.state['network_payload_bytes']-self.reserved_payload
                            reservation=min(1024**2,max(0,remaining),size-offset if size is not None else 1024**2)
                            self.reserved_payload+=reservation
                        if not reservation:
                            with self.lock:exhausted=self.state['network_payload_bytes']>=BUDGET
                            if exhausted:raise RuntimeError('Hard3GiB network payload cap')
                            time.sleep(.01);continue
                        try:chunk=response.read(reservation)
                        except BaseException:
                            with self.lock:self.reserved_payload-=reservation
                            raise
                        with self.lock:
                            self.reserved_payload-=reservation
                            self.state['network_payload_bytes']+=len(chunk)
                        if not chunk:break
                        output.write(chunk);offset+=len(chunk)
                        for h in hashes.values():h.update(chunk)
                        with self.lock:
                            if self.state['network_payload_bytes']>BUDGET:raise RuntimeError('Concurrent download payload exceeded cap')
                            self.state['files'][key]={'url':url,'complete':False,'received_file_bytes':offset,'purpose':purpose}
                            if offset-last_checkpoint>=16*1024**2:
                                output.flush();self.checkpoint();last_checkpoint=offset
                                print(json.dumps({'download':key,'file_MiB':round(offset/1024**2,1),'total_MiB':round(self.state['network_payload_bytes']/1024**2,1)}),flush=True)
                    output.flush();os.fsync(output.fileno())
                if size is not None and offset!=size:raise ValueError('Official source byte length differs')
                if publisher_sha1 and hashes['sha1'].hexdigest()!=publisher_sha1:raise ValueError('Official publisher SHA1 differs')
                if publisher_md5 and hashes['md5'].hexdigest()!=publisher_md5:raise ValueError('Official publisher MD5 differs')
                partial.replace(target)
                receipt={'url':url,'complete':True,'size_bytes':offset,'sha256':hashes['sha256'].hexdigest(),
                    'sha1':hashes['sha1'].hexdigest(),'md5':hashes['md5'].hexdigest(),'publisher_sha1':publisher_sha1,
                    'publisher_md5':publisher_md5,'purpose':purpose,'source_path':str(target),'finished_unix':time.time()}
                with self.lock:self.state['files'][key]=receipt;self.checkpoint()
                return receipt
            except Exception as error:
                with self.lock:
                    self.state['files'].setdefault(key,{})['last_error']=repr(error);self.checkpoint()
                offset=partial.stat().st_size if partial.exists() else 0
                if attempt==2:raise
                time.sleep(1)
        raise RuntimeError('Resumable download attempts exhausted')


def plan():
    metadata_root=ROOT/'data/m5_1/source-metadata';files=[]
    for language in ('en','ru'):
        status=json.loads((metadata_root/f'{language}-20261001-dumpstatus.json').read_text())
        if status['jobs']['articlesmultistreamdump']['status']!='done':raise ValueError('Dump is unfinished')
        chunks=[(k,v) for k,v in status['jobs']['articlesmultistreamdump']['files'].items() if '.xml-' in k and '-multistream-index' not in k]
        chunks.sort(key=lambda kv:int(kv[0].split('multistream')[1].split('.')[0]))
        for index,(name,entry) in enumerate(chunks[:2]):files.append({'key':name,'url':'https://dumps.wikimedia.org'+entry['url'],
            'size':entry['size'],'publisher_sha1':entry['sha1'],'publisher_md5':entry['md5'],
            'purpose':f'{language}-articles-{index+1}','initial':index==0})
        for name,entry in status['jobs']['pagepropstable']['files'].items():files.append({'key':name,
            'url':'https://dumps.wikimedia.org'+entry['url'],'size':entry['size'],'publisher_sha1':entry['sha1'],
            'publisher_md5':entry['md5'],'purpose':f'{language}-wikidata-groups','initial':True})
    return files


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'data/m5_1/sources-v1');p.add_argument('--include-second-chunks',action='store_true');a=p.parse_args()
    downloader=Downloader(a.root);manifest=a.root/'source_plan.json'
    if manifest.exists():sources=json.loads(manifest.read_text())
    else:
        llvm=resolve_llvm();sources={'llvm_commit':llvm,'wiki_snapshot':'20261001','files':plan(),
            'constraints_sha256':hashlib.sha256((ROOT/'docs/evidence/m5_1/corpus_constraints.json').read_bytes()).hexdigest()}
        sources['files'].extend([{'key':f'llvm-{llvm}.tar.gz','url':f'https://codeload.github.com/llvm/llvm-project/tar.gz/{llvm}','purpose':'code-llvm','initial':True},
            {'key':'llvm-LICENSE.txt','url':f'https://raw.githubusercontent.com/llvm/llvm-project/{llvm}/llvm/LICENSE.TXT','purpose':'license-llvm','initial':True},
            {'key':'clang-LICENSE.txt','url':f'https://raw.githubusercontent.com/llvm/llvm-project/{llvm}/clang/LICENSE.TXT','purpose':'license-clang','initial':True},
            {'key':'CC-BY-SA-4.0.html','url':'https://creativecommons.org/licenses/by-sa/4.0/legalcode.en','purpose':'license-wikipedia','initial':True},
            {'key':'Wikimedia-Terms.html','url':'https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use/en','purpose':'license-wikimedia','initial':True}])
        dump(manifest,sources)
    selected=[r for r in sources['files'] if r['initial'] or a.include_second_chunks]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[]
        for row in selected:
            options={k:v for k,v in row.items() if k not in ('initial',)}
            jobs.append(pool.submit(downloader.fetch,**options))
        for job in jobs:job.result()
    print(json.dumps({'download_complete':True,'network_payload_bytes':downloader.state['network_payload_bytes'],'files':len(selected)}),flush=True)

if __name__=='__main__':main()
