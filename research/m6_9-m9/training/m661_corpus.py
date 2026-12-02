"""M6.6.1 namespace adapter over immutable M66 reader methods and source leaves."""
from bisect import bisect_right
from collections import Counter,OrderedDict
import hashlib,json,sqlite3
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from training.m66_corpus import M66Corpus,ROOT,checked,verify_proof,need,sha,PROOF_FLAGS,DOMAINS,PARENT_PATH,PARENT_SHA
from training.m50_corpus import TOKENIZER_SHA256
from training.m63_corpus import M63Corpus
from training.m61_corpus import LazySegment
from training.m63_metadata import metadata_leaf

KIND='alice.m661.qualified-corpus.v1'


class M661Corpus(M66Corpus):
    def __init__(self,path,*,allow_unqualified=False,guard=lambda:None):
        path=Path(path).absolute()
        if path.is_dir():path/='manifest.json'
        need(path.resolve()==path and path.is_relative_to(ROOT/'data/m6_6_1'),'M661 namespace required')
        self.manifest_path,self.manifest_sha256=path,sha(path);self.manifest=m=json.loads(path.read_text())
        need(m.get('kind')==KIND and m.get('split')=='train'and m.get('tokenizer_sha256')==TOKENIZER_SHA256,'M661 corpus/tokenizer differs')
        verify_proof(m,PROOF_FLAGS,allow_unqualified)
        parent=m['parent_manifest'];need(parent['path']==PARENT_PATH and parent['sha256']==PARENT_SHA,'ImmutableM63 parent differs')
        self.parent=M63Corpus(checked(parent));self.extensions=[];self.ends=[len(self.parent)];self.cache=OrderedDict();self.series_cache=OrderedDict()
        seen={parent['path']}
        for item in m['extensions']:
            guard();segment_path=checked(item['manifest']);need(item['manifest']['path']not in seen,'Repeated source extension')
            seen.add(item['manifest']['path']);need(item['novelty']in('new','inherited'),'Explicit novelty required')
            segment=LazySegment(segment_path,'train');selection=None;overlay=None
            if item.get('selection'):
                index=checked(item['selection']);need(index.is_relative_to(ROOT/'data/m6_6')or index.is_relative_to(ROOT/'data/m6_6_1'),'Pinned derived selection required')
                need(index.stat().st_size%8==0,'Selection shape differs');selection=np.memmap(index,mode='r',dtype='<u8')if index.stat().st_size else np.empty(0,dtype='<u8')
                need(not len(selection)or(int(selection[-1])<len(segment)and np.all(selection[1:]>selection[:-1])),'Repeated/out of range selected source windows')
            if item.get('metadata'):
                metadata=checked(item['metadata']);need(metadata.is_relative_to(ROOT/'data/m6_6')or metadata.is_relative_to(ROOT/'data/m6_6_1'),'Pinned derived metadata required')
                overlay=sqlite3.connect(metadata.as_uri()+'?mode=ro&immutable=1',uri=True);overlay.execute('PRAGMA query_only=ON');overlay.execute('PRAGMA cache_size=-8192')
            self.extensions.append((segment,selection,overlay,item));self.ends.append(self.ends[-1]+(len(segment)if selection is None else len(selection)))
        self.split,self.sequence_length,self.seed='train',1024,m.get('order_seed',6611);self.tokenizer_sha256=TOKENIZER_SHA256
        totals=Counter(self.parent.manifest['targets_by_domain']);new=0
        for i in range(len(self.parent),len(self)):
            guard();row=self.window_metadata(i);totals[row['domain']]+=row['target_count']
            if row['novelty']=='new':new+=row['target_count']
        need(m['train_windows']==len(self)and m['unique_train_targets']==sum(totals.values())and m['targets_by_domain']=={d:totals[d]for d in DOMAINS}and m['new_unique_train_targets']==new,'M661 physical source capacities differ')
        self.info=dict(total_actual_targets=sum(totals.values()),targets_by_domain=dict(totals),windows=len(self),new_unique_train_targets=new,finite_nonrepeating=True,document_local=True)

    def window_metadata(self,index):
        values=super().window_metadata(index)
        source,local,overlay,item=self._location(index);leaf,raw=metadata_leaf(source,local);no=int(raw[0]);key=leaf.manifest_sha256,no
        if key not in self.series_cache:
            data=leaf.connection.execute('SELECT group_id,source_url,metadata_json FROM documents WHERE doc_no=?',(no,)).fetchone()
            need(data is not None,'Original source grouping missing');group,url,encoded=data;original=json.loads(encoded or'{}')
            literary=values['genre']in('Narrative','Literature')
            known=bool(group)and(literary or original.get('source_key','').startswith('progit-'))
            host=urlsplit(url or'').hostname or'';path=urlsplit(url or'').path
            family=values['family'];classification={}
            if item.get('novelty')=='new':
                # M66 predates explicit flags in these new record dictionaries;
                # prefer their sealed typed metadata over its code-domain proxy.
                for flag in('is_swe','is_encyclopedic'):
                    if flag in original:
                        need(type(original[flag])is bool,'Explicit new source flag must be boolean')
                        classification[flag]=original[flag]
            if host.endswith('.wikipedia.org')or host=='wikipedia.org':
                family='wikimedia:wikipedia'
                classification=dict(is_encyclopedic=True,genre='Encyclopedic',
                    topic='General Knowledge (encyclopedic)',metadata_classification_basis='original qualified Wikipedia source URL; no article-subject inference')
            elif host=='github.com'and len(path.strip('/').split('/'))>=2:family='repository:'+'/'.join(path.strip('/').split('/')[:2])
            elif values['origin']=='SYNTH'and'tinystories'in(values['family']+' '+original.get('source_id','')).casefold():family='synthetic:TinyStories'
            if values['domain']=='code':classification.update(topic='Software Engineering',metadata_classification_basis='qualified source-code domain')
            elif literary and values['topic']=='Unknown':classification.update(topic='General Language',metadata_classification_basis='existing qualified literary genre')
            self.series_cache[key]=dict(series=group if known else'Unknown',series_known=known,original_group_id=group,
                doc_key=hashlib.sha256((leaf.manifest_sha256+':train:'+str(no)).encode()).hexdigest(),family=family,**classification)
            if len(self.series_cache)>8192:self.series_cache.popitem(last=False)
        self.series_cache.move_to_end(key)
        return {**values,**self.series_cache[key]}
