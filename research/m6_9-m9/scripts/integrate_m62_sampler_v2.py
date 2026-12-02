"""Runner-only v2 metadata adaptation for the qualified M6.2 sampler.

One Acquisition supervisor measures its build/audit/Resume descendants. Import
has no effects; only new M6.2 index/evidence namespaces may be created.
"""
from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import Counter, OrderedDict
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
EXPECTED_BUDGET='358169fd054944de6d121b4dd86d5ead8a69e66c2640e85b553186f0964f93ca'
INHERITED_SAMPLER_DEADLINE=1793989018.083


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def dump_new(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())


def relative(path):return str(Path(path).resolve().relative_to(ROOT))


def ref(path):return {'path':relative(path),'bytes':Path(path).stat().st_size,'sha256':sha(path)}


def checked_ref(item):
    literal=ROOT/item['path'];path=literal.resolve()
    require(path==literal.absolute() and path.is_relative_to(ROOT) and path.is_file(),'Aliased/escaping input')
    require(('bytes' not in item or path.stat().st_size==item['bytes']) and sha(path)==item['sha256'],'Input SHA/size changed')
    return path


def validate_real_union(path):
    from training.m62_corpus import BASE,BASE_SHA,KIND
    path=Path(path).resolve()
    require(path.is_relative_to(ROOT/'data/m6_2') and path.name=='manifest.json','Qualified M62 manifest required')
    m=read(path)
    require(m.get('kind')==KIND and m.get('qualified') is True,'Actual corpus is pending or incompatible')
    require(m['baseline_manifest']['path']==BASE and m['baseline_manifest']['sha256']==BASE_SHA,'Historical M61 pin differs')
    checked_ref(m['baseline_manifest'])
    proof=read(checked_ref(m['qualification']))
    pending=read(checked_ref(proof['pending_manifest']))
    pending.update(qualified=True,qualification=m['qualification'])
    require(proof.get('passed') is True and pending==m and proof['actual_unique_train_targets']==m['unique_train_targets'],
            'Independent qualification/promoted source contents differ')
    return {'manifest':ref(path),'qualification':m['qualification'],'actual_unique_targets':m['unique_train_targets'],
            'targets_by_domain':m['targets_by_domain']}


def metadata_leaf(source,index):
    """Resolve actual window geometry, including M62 selections and closed M54.

    Metadata only. M54 heldout windows alias its segment1 leaf index: their doc_no
    must never be interpreted as an origin segment identifier.
    """
    require(type(index) is int and 0<=index<len(source),'Metadata window outside role')
    if hasattr(source,'parent') and hasattr(source,'ends'):
        if index<len(source.windows):
            parent,count=map(int,source.windows[index]);leaf,row=metadata_leaf(source.parent,parent)
            require(int(row[2])==count,'Selected M62 parent count differs');return leaf,row
        origin=bisect_right(source.ends,index)
        return metadata_leaf(source.segments[origin-1],index-source.ends[origin-1])
    if hasattr(source,'selection') and hasattr(source,'source'):
        local=index if source.selection is None else int(source.selection[index,0])
        leaf,row=metadata_leaf(source.source,local)
        if source.selection is not None:require(int(row[2])==int(source.selection[index,1]),'Historical selection count differs')
        return leaf,row
    if hasattr(source,'ends') and hasattr(source,'segments'):
        origin=bisect_right(source.ends,index);local=index-(source.ends[origin-1] if origin else 0)
        return metadata_leaf(source.segments[origin],local)
    if hasattr(source,'segments'):
        if getattr(source,'split','train')!='train':
            return metadata_leaf(source.segments[1],index)
        origin,local,count=map(int,source.windows[index]);leaf,row=metadata_leaf(source.segments[origin],local)
        require(int(row[2])==count,'Historical virtual count differs');return leaf,row
    return source,source.windows[index]


def sampler_window_metadata(source):
    """Read every original finite window through existing leaf geometry.

    LazySegment._doc intentionally returns a reduced token-row description.
    Scheduling needs only its domain and exact window target count; the
    existing MetadataAttributes lookup separately reads original genre,
    source and author metadata. No qualified reader/source file is changed.
    """
    require(getattr(source,'split','train')=='train','Train-only scheduling metadata')
    domains=OrderedDict()
    for index in range(len(source)):
        leaf,row=metadata_leaf(source,index);no,_,count=map(int,row)
        key=(id(leaf.connection),no)
        if key in domains:domain=domains[key];domains.move_to_end(key)
        else:
            document=leaf.connection.execute('SELECT domain FROM documents WHERE doc_no=?',(no,)).fetchone()
            require(document is not None,'Metadata window references missing original document')
            domain=document[0];domains[key]=domain
            if len(domains)>8192:domains.popitem(last=False)
        require(domain in ('ru','en','code') and 1<=count<=1024,'Original domain/window target count differs')
        yield dict(window_index=index,domain=domain,target_count=count)


class MetadataAttributes:
    """Bounded original metadata cache; no text, token or compressed blob SELECT."""
    def __init__(self):self.columns={};self.cache=OrderedDict();self.genres=Counter()
    def get(self,source,index,domain,target_count):
        from training.m62_quality import genre_from_historical
        leaf,row=metadata_leaf(source,index)
        require(int(row[2])==target_count,'Attribute window count differs')
        no=int(row[0]);connection=leaf.connection;key=(id(connection),no)
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        if id(connection) not in self.columns:
            self.columns[id(connection)]={r[1] for r in connection.execute('PRAGMA table_info(documents)')}
        fields=[x for x in ('doc_id','domain','source_id','source_url','metadata_json','author','authors') if x in self.columns[id(connection)]]
        values=connection.execute('SELECT '+','.join(fields)+' FROM documents WHERE doc_no=?',(no,)).fetchone()
        require(values is not None,'Window metadata document missing')
        doc=dict(zip(fields,values));metadata=json.loads(doc.get('metadata_json') or '{}')
        require(doc.get('domain',domain)==domain,'Attribute source domain differs')
        original=metadata.get('genre') or metadata.get('bucket') or ''
        genre=genre_from_historical(original,domain)
        source_id=doc.get('source_id') or metadata.get('source_id') or 'Unknown/unclassified'
        authors=metadata.get('author') or metadata.get('authors') or doc.get('author') or doc.get('authors')
        if isinstance(authors,list) and all(isinstance(x,str) and x.strip() for x in authors):
            author=json.dumps(authors,ensure_ascii=False,separators=(',',':'))
        elif isinstance(authors,str) and authors.strip():author=authors.strip()
        else:author='Unknown/unclassified'
        require(isinstance(source_id,str) and len(source_id)<=1024 and len(author)<=4096,'Unbounded source/author metadata')
        doc_key=hashlib.sha256((leaf.manifest_sha256+':'+leaf.split+':'+str(no)).encode()).hexdigest()
        value={'doc_key':doc_key,'doc_id':doc.get('doc_id') or 'Unknown/unclassified','domain':domain,
               'source_id':source_id,'author':author,'author_known':int(author!='Unknown/unclassified'),
               'genre':genre,'original_genre_attribute':original or None}
        self.cache[key]=value
        if len(self.cache)>8192:self.cache.popitem(last=False)
        return value


def array_digest(row):
    import numpy as np
    result={}
    for key in ('input_ids','targets','target_bytes'):
        value=np.asarray(row[key]);result[key]={'shape':list(value.shape),'dtype':str(value.dtype),
            'sha256':hashlib.sha256(value.tobytes()).hexdigest()}
    return result


def worker_build(args):
    from training.m62_corpus import M62Corpus
    from training.m62_sampler import build_domain_index,DomainAwareSampler
    from training.m62_quality import GENRES
    import numpy as np
    binding=read(args.evidence/'input_validation.json');budget=read(ROOT/'configs/m6_2/acquisition_budget.json')
    require(sha(__file__)==binding['runner_sha256'],'Integration source changed')
    def guard():
        require(time.time()<min(budget['deadline_unix'],binding['phase_deadline_unix']),'Finite sampler/global deadline reached')
        require(sha(ROOT/'configs/m6_2/acquisition_budget.json')==binding['budget_sha256'],'Frozen budget changed')
    guard();source=validate_real_union(args.manifest);data=M62Corpus(args.manifest)
    require(source==binding['source'] and data.info['total_actual_targets']==source['actual_unique_targets'],'Qualified source changed')
    database=args.evidence/'attributes.sqlite';connection=sqlite3.connect(database)
    connection.executescript('''PRAGMA cache_size=-32768;
    CREATE TABLE documents(doc_key TEXT PRIMARY KEY,doc_id TEXT,domain TEXT,source_id TEXT,author TEXT,author_known INTEGER,genre TEXT,original_genre_attribute TEXT);
    CREATE TABLE attributes(globalid INTEGER PRIMARY KEY,doc_key TEXT NOT NULL,domain TEXT NOT NULL,target INTEGER NOT NULL);
    CREATE INDEX attribute_documents ON attributes(doc_key);''')
    lookup=MetadataAttributes();totals=Counter();count=0;last=time.monotonic()
    def rows():
        nonlocal count,last
        for row in sampler_window_metadata(data):
            require(row['window_index']==count,'Corpus metadata skips/repeats window')
            attr=lookup.get(data,count,row['domain'],row['target_count'])
            require(attr['genre'] in GENRES,'Unknown genre normalization')
            connection.execute('INSERT OR IGNORE INTO documents VALUES(?,?,?,?,?,?,?,?)',tuple(attr[k] for k in ('doc_key','doc_id','domain','source_id','author','author_known','genre','original_genre_attribute')))
            connection.execute('INSERT INTO attributes VALUES(?,?,?,?)',(count,attr['doc_key'],row['domain'],row['target_count']))
            totals[row['domain']]+=row['target_count'];count+=1
            if count%8192==0:
                connection.commit();guard()
                temporary=args.evidence/'progress.next.json'
                temporary.write_text(json.dumps({'windows':count,'targets':sum(totals.values()),'time':time.time()})+'\n')
                os.replace(temporary,args.evidence/'progress.json')
            yield {**row,'genre':attr['genre']}
    try:
        index=build_domain_index(rows(),args.index,source_manifest_sha256=data.manifest_sha256,permutation_seed=6202,
                                 baseline_window_boundary=data.ends[0])
        connection.commit()
    finally:connection.close()
    require(count==len(data) and sum(totals.values())==source['actual_unique_targets'] and dict(totals)==source['targets_by_domain'],'Actual capacities differ')
    sampler=DomainAwareSampler(index);probes=[]
    indexes={0,len(data)-1,max(0,data.ends[0]-1)}
    if data.ends[0]<len(data):indexes.add(data.ends[0])
    for domain,queue in sampler.indexes.items():
        for pos in (0,len(queue)//2,len(queue)-1):indexes.add(int(queue[pos,0]))
        new=np.flatnonzero(queue[:,3]==1)
        if len(new):indexes.add(int(queue[int(new[0]),0]))
    for i in sorted(indexes):
        guard();row=data.window(i);leaf,raw=metadata_leaf(data,i)
        doc=leaf.connection.execute('SELECT doc_id,domain FROM documents WHERE doc_no=?',(int(raw[0]),)).fetchone()
        require(row['meta']['doc_id']==doc[0] and row['meta']['domain']==doc[1]
                and row['meta']['target_count']==int(raw[2])==int(np.count_nonzero(np.asarray(row['targets'])!=-100)),
                'Direct lazy row/document/target-mask differs')
        probes.append({'window_index':i,'doc_id':doc[0],'domain':doc[1],'target_count':int(raw[2]),
                       'origin':row['meta']['m62_origin'],'arrays':array_digest(row)})
    dump_new(args.evidence/'index_build_receipt.json',{'kind':'alice.m62.sampler-index-build.v1','passed':True,
        'source_manifest':source['manifest'],'index_manifest':ref(index),'attributes':ref(database),
        'actual_source_windows':count,'actual_unique_corpus_target_positions':sum(totals.values()),
        'targets_by_domain':dict(totals),'permutation_seed':6202,'baseline_window_boundary':data.ends[0],
        'direct_lazy_row_probes':probes,'author_policy':'Only explicit original author/authors metadata; unknown preserved, never inferred from source/title',
        'genre_policy':'genre_from_historical; unknown preserved','token_arrays_copied':False,'training_started':False})


def rss_tree(pid):
    todo=[pid];seen=set();values=[]
    while todo:
        p=todo.pop()
        if p in seen:continue
        seen.add(p)
        try:
            root=Path('/proc')/str(p)
            text=(root/'status').read_text().splitlines()
            values.append(next((int(s.split()[1])*1024 for s in text if s.startswith('VmRSS:')),0))
            for task in (root/'task').iterdir():todo.extend(map(int,(task/'children').read_text().split()))
        except (FileNotFoundError,ProcessLookupError):pass
    return values


def supervised(command,log,acquisition,pins,deadline):
    with log.open('xb') as output:
        process=subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,start_new_session=True,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'})
        try:
            while True:
                ended=os.waitid(os.P_PID,process.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
                if ended is not None:
                    require(ended.si_code==os.CLD_EXITED and ended.si_status==0,'Owned sampler phase failed; inspect '+str(log))
                    process.wait();break
                require(time.monotonic()<deadline,'Finite sampler allowance exhausted')
                acquisition.guard()
                require(all(sha(ROOT/name)==pin for name,pin in pins.items()),'Sampler/source pin changed during run')
                rss=rss_tree(process.pid)
                require(all(n<=acquisition.budget['worker_max_rss_bytes'] for n in rss)
                        and sum(rss)<=acquisition.budget['max_tree_rss_bytes'],'Sampler RSS bound reached')
                time.sleep(.5)
            acquisition.guard()
        except BaseException:
            if process.returncode is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait(timeout=5)
            raise


def main(args):
    if args.worker_build:worker_build(args);return
    from training.m62_acquisition import Acquisition
    require(0<args.max_seconds<=1800,'Sampler integration must be finite <=1800 seconds')
    args.index=args.index.absolute();args.evidence=args.evidence.absolute()
    require(args.index.resolve()==args.index and args.index.is_relative_to(ROOT/'data/m6_2') and not args.index.exists(),'New M62 index path required')
    require(args.evidence.resolve()==args.evidence and args.evidence.is_relative_to(ROOT/'docs/evidence/m6_2') and not args.evidence.exists(),'New M62 evidence path required')
    require(time.time()<INHERITED_SAMPLER_DEADLINE,'Original combined sampler deadline elapsed')
    args.evidence.mkdir(parents=True);acquisition=Acquisition();started=time.monotonic()
    deadline=started+min(args.max_seconds,max(0,INHERITED_SAMPLER_DEADLINE-time.time()))
    resource_status=None
    try:
        require(acquisition.budget_sha256==EXPECTED_BUDGET,'Unexpected frozen M62 budget')
        source=validate_real_union(args.manifest)
        pins={name:sha(ROOT/name) for name in ('scripts/integrate_m62_sampler_v2.py','scripts/audit_m62_sampler.py',
            'training/m62_sampler.py','training/m62_corpus.py','training/m62_acquisition.py','training/m62_quality.py')}
        pins[source['manifest']['path']]=source['manifest']['sha256']
        acquisition.guard(reserve_bytes=int(source['actual_unique_targets']/1024+100000)*800+(64<<20))
        dump_new(args.evidence/'input_validation.json',{'passed':True,'source':source,'runner_sha256':sha(__file__),
            'budget_sha256':acquisition.budget_sha256,'phase_deadline_unix':min(time.time()+args.max_seconds,INHERITED_SAMPLER_DEADLINE),
            'inherited_sampler_absolute_deadline_unix':INHERITED_SAMPLER_DEADLINE,
            'prior_failed_integration_evidence':ref(ROOT/'docs/evidence/m6_2/sampler_final_v1/failure.json'),
            'permutation_seed':6202,'source_pins':pins,'budget_origin_or_deadline_reset':False})
        supervised([sys.executable,str(Path(__file__).resolve()),'--manifest',str(args.manifest.resolve()),'--index',str(args.index),
                    '--evidence',str(args.evidence),'--worker-build'],args.evidence/'build_run.txt',acquisition,pins,deadline)
        build=read(args.evidence/'index_build_receipt.json')
        supervised([sys.executable,str(ROOT/'scripts/audit_m62_sampler.py'),'--manifest',str(args.index/'manifest.json'),
            '--attributes',str(checked_ref(build['attributes'])),'--attributes-sha256',build['attributes']['sha256'],
            '--source-manifest',str(args.manifest.resolve()),
            '--output',str(args.evidence/'independent_profiles'),'--require-new-material','--expected-seed','6202',
            '--supervised-budget-sha256',acquisition.budget_sha256,'--max-seconds',str(max(.1,deadline-time.monotonic()))],
            args.evidence/'audit_run.txt',acquisition,pins,deadline)
        audit=read(args.evidence/'independent_profiles/comparison_receipt.json')
        require(build['passed'] and audit['passed'] and audit['source_manifest_sha256']==source['manifest']['sha256']
                and audit['index_manifest_sha256']==sha(args.index/'manifest.json'),'Sampler audit/source binding differs')
        acquisition.guard()
        resource_status=acquisition.close()
        require(not resource_status.get('over_budget'),'Original resource budget exceeded; integration cannot pass')
        require(time.time()<=INHERITED_SAMPLER_DEADLINE and time.monotonic()<=deadline,
                'Original combined sampler completion deadline exceeded; no PASS')
        dump_new(args.evidence/'integration_receipt.json',{'kind':'alice.m62.actual-corpus-sampler-integration.v1','passed':True,
            'source_manifest':source['manifest'],'index_manifest':build['index_manifest'],'attributes':build['attributes'],
            'qualified_unique_targets':source['actual_unique_targets'],'targets_by_domain':source['targets_by_domain'],
            'profiles':audit['profiles'],'audit_receipt':ref(args.evidence/'independent_profiles/comparison_receipt.json'),
            'permutation_seed':6202,'fresh_process_resume':True,'metadata_only_index':True,'historical_inputs_written':False,
            'training_started':False,'GPU_used':False,'network_requests':0,'resource_close':resource_status,
            'wall_s':time.monotonic()-started})
    except BaseException as exc:
        dump_new(args.evidence/'failure.json',{'passed':False,'error':type(exc).__name__+': '+str(exc),'partials_retained':True,
            'training_started':False});raise
    finally:
        if resource_status is None:resource_status=acquisition.close()
        dump_new(args.evidence/'resource_final.json',resource_status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--index',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True);p.add_argument('--max-seconds',type=float,default=1800)
    p.add_argument('--worker-build',action='store_true',help=argparse.SUPPRESS)
    main(p.parse_args())
