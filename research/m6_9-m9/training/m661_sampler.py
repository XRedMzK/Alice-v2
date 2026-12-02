"""Finite whole-window language profiles over a qualified M6.6.1 corpus.

The queue merge reuses the accepted M6.6 rational-finish algorithm. Selection
is separate: integer category flow, bounded proportional allocation, and no
replacement or truncated source windows. Independent replay uses cross-products.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import sqlite3

import numpy as np

from training.m66_corpus import checked, need, sha
from training.m66_sampler import _Merge, canonical
from training.m51_corpus import M51Corpus

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/m6_6_1"
KIND = "alice.m661.language-profile-index.v1"
STATE_KIND = "alice.m661.language-profile-state.v1"
DOMAINS = ("ru", "en", "code")
PROFILE_WEIGHTS = {"A": {"ru": 40, "en": 40, "code": 20},
                   "B": {"ru": 45, "en": 40, "code": 15}}
CAPS = {"is_encyclopedic": 45, "is_swe": 22, "known_series": 10, "family": 60}
HORIZONS = (1_580_000_000, 1_000_000_000)
MAX_WINDOW = 1024
AXES = ("domain", "topic", "genre", "origin", "family", "series", "series_known",
        "is_swe", "is_encyclopedic", "cohort", "collector", "novelty")
PROOF_FLAGS = ("whole_source_windows", "no_replacement", "profile_capacities_verified",
               "independent_proportional_merge_verified", "concentration_controls_passed")


class InfeasibleProfile(ValueError):
    pass


def reference(path):
    p = Path(path)
    return {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)}


def write_new(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write("\n")


def readonly(path):
    db = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON"); db.execute("PRAGMA cache_size=-32768")
    return db


def _labels(row):
    known = row.get("series_known") is True
    series = row.get("series", "Unknown") if known else "Unknown"
    out = {"cohort": "unknown", "collector": "unknown", "novelty": "inherited", **row,
           "series": series, "series_known": known}
    for key in AXES:
        need(key in out, "Missing typed profile metadata: " + key)
    need(out["domain"] in DOMAINS and out["origin"] in ("HUMAN", "SYNTH", "UNKNOWN"), "Invalid profile domain/origin")
    need(all(type(out[k]) is bool for k in ("series_known", "is_swe", "is_encyclopedic")), "Profile boolean metadata differs")
    for key in ("topic", "genre", "family", "series"):
        need(isinstance(out[key], str) and 0 < len(out[key]) <= 4096, "Invalid profile metadata label")
    need(not (out["is_swe"] and out["is_encyclopedic"]),
         "This fixed profile allocator requires disjoint SWE/encyclopedia categories")
    return {key: out[key] for key in AXES}


def build_catalogue(source, output, *, seed=661, guard=lambda: None):
    """One metadata-only source scan; no token decoding or source rewriting."""
    output = Path(output).absolute()
    need(output.resolve() == output and output.is_relative_to(BASE) and not output.exists(), "New M661 catalogue path required")
    output.mkdir(parents=True)
    db = sqlite3.connect(output / "metadata.sqlite")
    db.execute("PRAGMA cache_size=-65536"); db.execute("PRAGMA temp_store=MEMORY")
    db.executescript("CREATE TABLE windows(source INTEGER PRIMARY KEY,target INTEGER NOT NULL,stratum INTEGER NOT NULL,priority BLOB NOT NULL,doc_key TEXT NOT NULL);"
                     "CREATE TABLE strata(id INTEGER PRIMARY KEY,metadata_json TEXT NOT NULL);"
                     "CREATE TABLE documents(doc_key TEXT PRIMARY KEY,series_identity TEXT NOT NULL,series_known INTEGER NOT NULL);")
    strata, keys, previous, total = [], {}, -1, 0
    pending, documents = [], {}
    try:
        for row in source.iter_window_metadata():
            if row["window_index"] % 8192 == 0: guard()
            i, count = row["window_index"], row["target_count"]
            need(type(i) is int and i == previous + 1 and type(count) is int and 1 <= count <= MAX_WINDOW,
                 "Catalogue source IDs/counts must be contiguous literal whole windows")
            labels = _labels(row); key = canonical(labels)
            need(isinstance(row.get("doc_key"), str) and len(row["doc_key"]) <= 4096, "Stable document identity required")
            doc_key = row["doc_key"]
            document = (row.get("series", "Unknown"), int(labels["series_known"]))
            if doc_key in documents:
                need(documents[doc_key] == document, "One document changes series provenance")
            else:
                documents[doc_key] = document
                db.execute("INSERT INTO documents VALUES(?,?,?)", (doc_key, *document))
            if key not in keys:
                number = len(strata); need(number < 8192, "Profile strata exceed fixed metadata bound")
                keys[key] = number
                item = {**labels, "windows": 0, "targets": 0,
                        "tie": hashlib.sha256((str(seed) + ":" + key).encode()).hexdigest()}
                strata.append(item); db.execute("INSERT INTO strata VALUES(?,?)", (number, key))
            number = keys[key]; strata[number]["windows"] += 1; strata[number]["targets"] += count
            priority = hashlib.sha256(("alice.m66.stratum.v1\0" + str(seed) + "\0" + source.manifest_sha256 + "\0" + key + "\0" + str(i)).encode()).digest()
            pending.append((i, count, number, priority, doc_key)); previous = i; total += count
            if len(pending) == 4096:
                db.executemany("INSERT INTO windows VALUES(?,?,?,?,?)", pending); pending.clear(); db.commit()
        if pending: db.executemany("INSERT INTO windows VALUES(?,?,?,?,?)", pending)
        db.commit(); db.execute("CREATE INDEX queue_order ON windows(stratum,priority,source)"); db.commit()
    finally:
        db.close()
    need(previous + 1 == len(source) and total == source.info["total_actual_targets"], "Catalogue lost source capacity")
    manifest = {"kind": "alice.m661.profile-source-catalogue.v1", "source_manifest": reference(source.manifest_path),
                "source_manifest_sha256": source.manifest_sha256, "source_windows": previous + 1,
                "source_targets": total, "seed": seed, "strata": strata,
                "metadata": reference(output / "metadata.sqlite"), "axes": list(AXES),
                "documents": len(documents), "Unknown_series_scope": "Preserved original per-document identity in DB; Unknown scheduling bucket is not an independent-series certificate.",
                "network": False, "model_training": False}
    path = output / "manifest.json"; write_new(path, manifest)
    return path


class _Flow:
    def __init__(self): self.edges = {}
    def edge(self, a, b, capacity):
        forward = [b, int(capacity), None, int(capacity)]; back = [a, 0, forward, 0]
        forward[2] = back; self.edges.setdefault(a, []).append(forward); self.edges.setdefault(b, []).append(back)
        return forward
    def maxflow(self, start, end):
        result = 0
        while True:
            parent = {start: None}; queue = deque([start])
            while queue and end not in parent:
                node = queue.popleft()
                for edge in self.edges[node]:
                    if edge[1] and edge[0] not in parent: parent[edge[0]] = (node, edge); queue.append(edge[0])
            if end not in parent: return result
            size, node = 1 << 63, end
            while node != start:
                previous, edge = parent[node]; size = min(size, edge[1]); node = previous
            node = end
            while node != start:
                previous, edge = parent[node]; edge[1] -= size; edge[2][1] += size; node = previous
            result += size


def _category(item): return "swe" if item["is_swe"] else "encyclopedic" if item["is_encyclopedic"] else "other"


def allocation(strata, profile, horizon):
    need(profile in PROFILE_WEIGHTS and type(horizon) is int and horizon > 0, "Fixed profile and finite horizon required")
    reserve = MAX_WINDOW * len(strata)
    # Every stratum can lose <MAX_WINDOW during whole-window rounding. Apply
    # caps against that conservative lower bound on the final denominator.
    limits = {name: max(0, (horizon-reserve) * percent // 100) for name, percent in CAPS.items()}
    available = Counter(); bucket_items = {}
    for number, item in enumerate(strata):
        bucket = item["domain"], _category(item)
        available[bucket] += item["targets"]; bucket_items.setdefault(bucket, []).append(number)
    # Cap a repeated known literary work before flow, not after oversampling it.
    effective = {}
    for bucket, numbers in bucket_items.items():
        series = Counter()
        unknown = 0
        for number in numbers:
            item = strata[number]
            if item["series_known"]: series[item["series"]] += item["targets"]
            else: unknown += item["targets"]
        effective[bucket] = unknown + sum(min(n, limits["known_series"]) for n in series.values())
    quotas = {d: horizon * PROFILE_WEIGHTS[profile][d] // 100 for d in DOMAINS}
    flow = _Flow(); links = {}
    for d in DOMAINS:
        flow.edge("start", "d:" + d, quotas[d])
        # Preserve scarce explanatory/technical language before spending the
        # remaining quota on abundant encyclopedic text. CODE still shares
        # the unchanged global SWE cap through the same residual flow graph.
        for category in ("other", "swe", "encyclopedic"):
            links[d, category] = flow.edge("d:" + d, "c:" + category, effective.get((d, category), 0))
    flow.edge("c:other", "end", horizon)
    flow.edge("c:encyclopedic", "end", limits["is_encyclopedic"])
    flow.edge("c:swe", "end", limits["is_swe"])
    if flow.maxflow("start", "end") != horizon:
        raise InfeasibleProfile("Domain/category capacities cannot satisfy horizon without relaxed caps or replacement")
    budgets = {bucket: edge[3] - edge[1] for bucket, edge in links.items()}
    assigned = [0] * len(strata); series_used, family_used = Counter(), Counter()
    # Deterministic capped proportional water filling within each domain/category.
    for bucket in sorted(budgets):
        remaining = budgets[bucket]; numbers = bucket_items.get(bucket, [])
        while remaining:
            room = {}
            for number in numbers:
                item = strata[number]; amount = item["targets"] - assigned[number]
                amount = min(amount, limits["family"] - family_used[item["family"]])
                if item["series_known"]: amount = min(amount, limits["known_series"] - series_used[item["series"]])
                if amount > 0: room[number] = amount
            total_room = sum(room.values())
            if total_room < remaining:
                raise InfeasibleProfile("Series/family capped capacity is insufficient for the fixed category allocation")
            progress = 0
            for number in sorted(room, key=lambda n: strata[n]["tie"]):
                item = strata[number]
                amount = min(room[number], max(1, remaining * room[number] // total_room), remaining - progress)
                amount = min(amount, limits["family"] - family_used[item["family"]])
                if item["series_known"]: amount = min(amount, limits["known_series"] - series_used[item["series"]])
                if amount <= 0: continue
                assigned[number] += amount; progress += amount; family_used[item["family"]] += amount
                if item["series_known"]: series_used[item["series"]] += amount
                if progress == remaining: break
            if not progress: raise InfeasibleProfile("Finite quota allocation made no progress")
            remaining -= progress
    return assigned, dict(requested_horizon=horizon, requested_domain_targets=quotas,
                          conservative_rounding_reserve=reserve, allocation_limits=limits,
                          available_domain_targets={d:sum(n for (domain,_),n in available.items() if domain==d) for d in DOMAINS},
                          allocated_domain_category_targets={d+":"+c:n for (d,c),n in budgets.items()})


def build_profile(catalogue_path, output, *, profile, horizon, guard=lambda: None):
    catalogue_path = Path(catalogue_path); catalogue = json.loads(catalogue_path.read_text())
    need(catalogue["kind"] == "alice.m661.profile-source-catalogue.v1", "Profile catalogue kind differs")
    quotas, allocation_info = allocation(catalogue["strata"], profile, horizon)
    output = Path(output).absolute()
    need(output.resolve() == output and output.is_relative_to(BASE) and not output.exists(), "New M661 profile namespace required")
    output.mkdir(parents=True)
    db = readonly(checked(catalogue["metadata"]))
    strata, total, selected = [], 0, 0
    try:
        for number, original in enumerate(catalogue["strata"]):
            guard(); quota = quotas[number]
            if quota <= 0: continue
            item = dict(original); queue = output / f"stratum-{number:04d}.i64"
            cumulative, count, buffer = 0, 0, []
            with queue.open("xb") as f:
                for index, targets in db.execute("SELECT source,target FROM windows WHERE stratum=? ORDER BY priority,source", (number,)):
                    if cumulative + targets > quota: continue
                    cumulative += targets; count += 1; buffer.append((index, targets, cumulative))
                    if len(buffer) == 8192:
                        np.asarray(buffer,dtype="<i8").tofile(f); buffer.clear(); guard()
                    if cumulative == quota: break
                if buffer: np.asarray(buffer,dtype="<i8").tofile(f)
            if not count: continue
            need(0 <= quota-cumulative < MAX_WINDOW, "Whole-window selection deficit exceeds quantization bound")
            item.update(catalogue_stratum=number, windows=count, targets=cumulative, nominal_target_quota=quota, queue=reference(queue))
            strata.append(item); total += cumulative; selected += count
    finally: db.close()
    need(total > 0, "Empty finite language profile")
    manifest = {"kind":KIND,"qualified":False,"split":"train","profile":profile,"weights":PROFILE_WEIGHTS[profile],
                "seed":catalogue["seed"],"source_manifest_sha256":catalogue["source_manifest_sha256"],
                "source_windows":catalogue["source_windows"],"source_targets":catalogue["source_targets"],
                "catalogue":reference(catalogue_path),"train_windows":selected,"unique_train_targets":total,
                "strata":strata,"caps_percent":CAPS,"allocation":allocation_info,"whole_windows":True,
                "no_replacement":True,"quantization_max_source_window":MAX_WINDOW,
                "model_training":False,"merge":"Unchanged M66 exact cumulative-stratum-targets / actual-selected-stratum-capacity rational finish"}
    # Preserve the accepted merge math, with a domain level above fine strata.
    # A large CODE queue must not frontload while many tiny literary queues
    # wait for their first virtual finish. Domain totals are actual labels.
    category_strata=[]
    for domain in DOMAINS:
        for category in('other','encyclopedic','swe'):
            leaves=[item for item in strata if item['domain']==domain and _category(item)==category]
            if not leaves:continue
            part=_Merge({'strata':leaves});category_path=output/('category-'+domain+'-'+category+'.i64')
            cumulative=0;count=0;buffer=[]
            with category_path.open('xb')as f:
                while True:
                    try:item=part.next_ref()
                    except StopIteration:break
                    cumulative+=item.target_count;count+=1;buffer.append((item.source_window_index,item.target_count,cumulative))
                    if len(buffer)==8192:np.asarray(buffer,dtype='<i8').tofile(f);buffer.clear();guard()
                if buffer:np.asarray(buffer,dtype='<i8').tofile(f)
            category_strata.append(dict(domain=domain,category=category,targets=cumulative,windows=count,
                tie=hashlib.sha256((str(catalogue['seed'])+':category:'+domain+':'+category).encode()).hexdigest(),queue=reference(category_path)))
    manifest['category_strata']=category_strata
    domain_strata=[]
    for domain in DOMAINS:
        leaves=[item for item in category_strata if item['domain']==domain]
        if not leaves:continue
        part=_Merge({'strata':leaves});domain_path=output/('domain-'+domain+'.i64')
        cumulative=0;count=0;buffer=[]
        with domain_path.open('xb')as f:
            while True:
                try:item=part.next_ref()
                except StopIteration:break
                cumulative+=item.target_count;count+=1;buffer.append((item.source_window_index,item.target_count,cumulative))
                if len(buffer)==8192:np.asarray(buffer,dtype='<i8').tofile(f);buffer.clear();guard()
            if buffer:np.asarray(buffer,dtype='<i8').tofile(f)
        domain_strata.append(dict(domain=domain,targets=cumulative,windows=count,
            tie=hashlib.sha256((str(catalogue['seed'])+':domain:'+domain).encode()).hexdigest(),queue=reference(domain_path)))
    manifest['domain_strata']=domain_strata
    manifest['merge']='Unchanged M66 rational finish: fine genre/family/series strata -> domain/category queues -> domain queues -> complete profile'
    engine = _Merge({'strata':domain_strata}); order_path=output/"all-windows.u64"; buffer=[]
    with order_path.open("xb")as f:
        while True:
            try: item=engine.next_ref()
            except StopIteration: break
            buffer.append(item.source_window_index)
            if len(buffer)==8192: np.asarray(buffer,dtype="<u8").tofile(f);buffer.clear();guard()
        if buffer:np.asarray(buffer,dtype="<u8").tofile(f)
    manifest["order"]={**reference(order_path),"dtype":"<u8","count":selected}
    path=output/"pending_manifest.json";write_new(path,manifest);return path


class M661ProfileSampler(_Merge):
    def __init__(self,path,*,allow_unqualified=False):
        path=Path(path).absolute()
        need(path.resolve()==path and path.is_relative_to(BASE),"M661 profile namespace required")
        self.manifest_path,self.manifest_sha256=path,sha(path);m=json.loads(path.read_text())
        need(m.get("kind")==KIND and m.get("split")=="train","Profile kind/role differs")
        if m.get("qualified")is not True:need(allow_unqualified,"Pending profile requires explicit audit-only access")
        else:
            proof=json.loads(checked(m["qualification"]).read_text());pending=json.loads(checked(proof["pending_manifest"]).read_text())
            pending.update(qualified=True,qualification=m["qualification"])
            need(proof.get("passed")is True and pending==m and all(proof.get(k)is True for k in PROOF_FLAGS),"Profile proof does not bind exact manifest")
            need(proof["actual_unique_train_targets"]==m["unique_train_targets"]and proof["train_windows"]==m["train_windows"],"Profile proof capacity differs")
        self.profile_manifest=m
        runtime={**m,'leaf_strata':m['strata'],'strata':m['domain_strata']}
        super().__init__(runtime);entry=m["order"];p=checked(entry)
        need(entry["dtype"]=="<u8"and entry["count"]==m["train_windows"]and p.stat().st_size==8*entry["count"],"Profile order shape differs")
        self.order=np.memmap(p,mode="r",dtype="<u8",shape=(entry["count"],))
    def state_dict(self):
        return dict(kind=STATE_KIND,manifest_sha256=self.manifest_sha256,source_manifest_sha256=self.manifest["source_manifest_sha256"],
                    profile=self.manifest["profile"],positions=list(self.positions),emitted_targets=self.emitted_targets)
    def load_state_dict(self,state):
        own=self.state_dict()
        need(set(state)==set(own)and all(state[k]==own[k]for k in("kind","manifest_sha256","source_manifest_sha256","profile")),"Profile Resume identity differs")
        positions=state["positions"]
        need(isinstance(positions,list)and len(positions)==len(self.queues)and all(type(p)is int and 0<=p<=len(q)for p,q in zip(positions,self.queues)),"Profile Resume positions invalid")
        total=sum(int(q[p-1,2])if p else 0 for p,q in zip(positions,self.queues))
        need(type(state["emitted_targets"])is int and state["emitted_targets"]==total,"Profile Resume targets differ")
        emitted,following=[],[]
        for i,(p,q)in enumerate(zip(positions,self.queues)):
            item=self.manifest["strata"][i]
            if p:emitted.append((Fraction(int(q[p-1,2]),item["targets"]),item["tie"],i))
            if p<len(q):following.append((Fraction(int(q[p,2]),item["targets"]),item["tie"],i))
        need(not emitted or not following or max(emitted)<min(following),"Profile Resume is not a consistent merge prefix")
        self.positions,self.emitted_targets=list(positions),total;self._rebuild()


@dataclass
class _Finish:
    numerator:int
    denominator:int
    tie:str
    stratum:int
    def __lt__(self,other):
        left,right=self.numerator*other.denominator,other.numerator*self.denominator
        return left<right if left!=right else(self.tie,self.stratum)<(other.tie,other.stratum)


def _add(bucket,labels,count):
    bucket["targets"]=bucket.get("targets",0)+count
    for axis in("domain","topic","genre","origin","family","cohort","collector","novelty"):
        values=bucket.setdefault(axis,{});label=labels[axis];values[label]=values.get(label,0)+count
    if labels["series_known"]:
        values=bucket.setdefault("known_series",{});label=labels["series"];values[label]=values.get(label,0)+count
    else:bucket["unknown_series_targets"]=bucket.get("unknown_series_targets",0)+count
    for flag in("is_swe","is_encyclopedic"):bucket[flag]=bucket.get(flag,0)+int(labels[flag])*count


def _metrics(bucket):
    n=bucket.get("targets",0)
    return dict(targets=n,domain_shares={k:v/n for k,v in bucket.get("domain",{}).items()}if n else{},
                swe_share=bucket.get("is_swe",0)/n if n else 0,encyclopedic_share=bucket.get("is_encyclopedic",0)/n if n else 0,
                max_known_series_share=max(bucket.get("known_series",{}).values(),default=0)/n if n else 0,
                max_family_share=max(bucket.get("family",{}).values(),default=0)/n if n else 0)


def _violations(bucket,*,quantized):
    n=bucket["targets"];slack=MAX_WINDOW if quantized else 0;out=[]
    for flag in("is_swe","is_encyclopedic"):
        if 100*bucket.get(flag,0)>CAPS[flag]*n+100*slack:out.append(flag)
    for axis,cap in(("known_series",CAPS["known_series"]),("family",CAPS["family"])):
        if any(100*v>cap*n+100*slack for v in bucket.get(axis,{}).values()):out.append(axis)
    return out


def audit_catalogue(source,catalogue_path,*,guard=lambda:None):
    catalogue=json.loads(Path(catalogue_path).read_text());db=readonly(checked(catalogue["metadata"]));strata=catalogue["strata"]
    need(catalogue["source_manifest_sha256"]==source.manifest_sha256,"Catalogue source identity differs")
    counts=Counter();targets=Counter();i=-1
    try:
        cursor=iter(db.execute("SELECT source,target,stratum,priority,doc_key FROM windows ORDER BY source"))
        for row in source.iter_window_metadata():
            i=row["window_index"]
            if i%8192==0:guard()
            stored=next(cursor,None);need(stored is not None and stored[0]==i and stored[1]==row["target_count"]and stored[4]==row["doc_key"],"Catalogue original source coordinate differs")
            labels=_labels(row);key=canonical(labels);number=stored[2]
            need({k:strata[number][k]for k in AXES}==labels,"Catalogue classification differs from qualified source")
            priority=hashlib.sha256(("alice.m66.stratum.v1\0"+str(catalogue["seed"])+"\0"+source.manifest_sha256+"\0"+key+"\0"+str(i)).encode()).digest()
            need(stored[3]==priority,"Catalogue seeded priority differs")
            counts[number]+=1;targets[number]+=row["target_count"]
        need(next(cursor,None)is None and i+1==catalogue["source_windows"],"Catalogue omits/adds source IDs")
        need(all(counts[j]==s["windows"]and targets[j]==s["targets"]for j,s in enumerate(strata)),"Catalogue stratum capacity differs")
    finally:db.close()
    overall={}
    for item in strata:_add(overall,item,item["targets"])
    return dict(passed=True,source_windows=i+1,source_targets=sum(targets.values()),original_metadata_replayed=True,overall=overall)


def audit_profile(path,*,blocks_path=None,guard=lambda:None):
    """All selected IDs replayed with an independently implemented integer merge."""
    sampler=M661ProfileSampler(path,allow_unqualified=True);m=sampler.manifest
    catalogue=json.loads(checked(m["catalogue"]).read_text());db=readonly(checked(catalogue["metadata"]))
    positions=[0]*len(sampler.queues);heap=[];seen=np.zeros(m["source_windows"],dtype=np.bool_)
    source_stratum=np.full(m['source_windows'],-1,dtype='<i4');leaf_queues=[]
    for i,item in enumerate(m['leaf_strata']):
        q=np.memmap(checked(item['queue']),mode='r',dtype='<i8',shape=(item['windows'],3));leaf_queues.append(q)
        expected=iter(db.execute("SELECT source,target,priority FROM windows WHERE stratum=? ORDER BY priority,source",(item["catalogue_stratum"],)))
        quota=item["nominal_target_quota"];selected_targets=0;expected_rows=[]
        # Independent whole-window subset reconstruction from every candidate.
        for source,count,priority in expected:
            if selected_targets+count<=quota:
                selected_targets+=count;expected_rows.append((source,count,selected_targets))
            if selected_targets==quota:break
        need(len(expected_rows)==len(q)and np.array_equal(np.asarray(expected_rows,dtype='<i8'),q),"Profile queue differs from deterministic whole-window source selection")
        need(item["targets"]==selected_targets,"Selected stratum target capacity differs")
        need(np.all(source_stratum[q[:,0]]==-1),'Selected fine strata repeat a source window')
        source_stratum[q[:,0]]=i
    def verify_intermediate(q,children,child_queues):
        local_heap=[];local_positions={};cumulative=0;seen_rows=0
        for i,(item,child)in enumerate(zip(children,child_queues)):
            local_positions[i]=0;heapq.heappush(local_heap,_Finish(int(child[0,2]),item['targets'],item['tie'],i))
        while local_heap:
            current=heapq.heappop(local_heap);i=current.stratum;leaf=child_queues[i];pos=local_positions[i]
            source,count,_=map(int,leaf[pos]);cumulative+=count
            need(np.array_equal(q[seen_rows],np.asarray((source,count,cumulative))), 'Intermediate queue differs from independent hierarchical merge')
            seen_rows+=1;local_positions[i]+=1
            if local_positions[i]<len(leaf):
                item=children[i];heapq.heappush(local_heap,_Finish(int(leaf[local_positions[i],2]),item['targets'],item['tie'],i))
            if seen_rows%8192==0:guard()
        need(seen_rows==len(q),'Intermediate queue omits source windows')
    category_queues=[]
    for item in m['category_strata']:
        q=np.memmap(checked(item['queue']),mode='r',dtype='<i8',shape=(item['windows'],3));category_queues.append(q)
        matches=[i for i,s in enumerate(m['leaf_strata'])if s['domain']==item['domain']and _category(s)==item['category']]
        verify_intermediate(q,[m['leaf_strata'][i]for i in matches],[leaf_queues[i]for i in matches])
    # Reconstruct both hierarchy levels without _Merge as its own oracle.
    for domain_number,q in enumerate(sampler.queues):
        domain=m['strata'][domain_number]['domain'];matches=[i for i,s in enumerate(m['category_strata'])if s['domain']==domain]
        verify_intermediate(q,[m['category_strata'][i]for i in matches],[category_queues[i]for i in matches])
        item=m['strata'][domain_number];heapq.heappush(heap,_Finish(int(q[0,2]),item['targets'],item['tie'],domain_number))
    overall,tail,first100,first10={}, {}, {}, {};small,large={},{}
    offset=0;tail_start=9*m["unique_train_targets"]//10;violations=[];small_summary=[];large_blocks=[];emitted=0
    stream=None
    if blocks_path:
        stream=gzip.open(Path(blocks_path),'xt',encoding='utf-8')
    def finish_bucket(number,bucket,interval):
        metric=_metrics(bucket);full=bucket['targets']==interval
        problems=_violations(bucket,quantized=True)if full else[]
        if problems:violations.append({'interval':interval,'target_start':number*interval,'reasons':problems})
        result={'target_start':number*interval,'full_interval':full,**metric}
        if interval==100_000:
            small_summary.append(result)
            if stream:stream.write(json.dumps(result,sort_keys=True)+'\n')
        else:large_blocks.append({'target_start':number*interval,**bucket,**metric})
    try:
        while heap:
            if emitted%8192==0:guard()
            current=heapq.heappop(heap);i=current.stratum;q=sampler.queues[i];pos=positions[i]
            source,count,_=map(int,q[pos]);labels=m['leaf_strata'][int(source_stratum[source])]
            need(0<=source<m['source_windows']and not seen[source]and int(sampler.order[emitted])==source,'Profile source repeated or order differs from independent rational merge')
            seen[source]=True;_add(overall,labels,count);end=offset+count
            _add(tail,labels,max(0,end-max(tail_start,offset)))if end>tail_start else None
            if offset<100_000:_add(first100,labels,min(end,100_000)-offset)
            if offset<10_000_000:_add(first10,labels,min(end,10_000_000)-offset)
            for interval,buckets in((100_000,small),(10_000_000,large)):
                cursor=offset
                while cursor<end:
                    number=cursor//interval;size=min(end,(number+1)*interval)-cursor
                    bucket=buckets.setdefault(number,{});_add(bucket,labels,size);cursor+=size
                    if cursor==(number+1)*interval:finish_bucket(number,buckets.pop(number),interval)
            offset=end;emitted+=1;positions[i]+=1
            if positions[i]<len(q):
                item=m['strata'][i];heapq.heappush(heap,_Finish(int(q[positions[i],2]),item['targets'],item['tie'],i))
        for number,bucket in small.items():finish_bucket(number,bucket,100_000)
        for number,bucket in large.items():finish_bucket(number,bucket,10_000_000)
    finally:
        db.close()
        if stream:stream.close()
    need(emitted==len(sampler.order)==m['train_windows']and offset==m['unique_train_targets'],'Full profile traversal capacity differs')
    whole_violations=_violations(overall,quantized=False);tail_violations=_violations(tail,quantized=True)
    actual_by_domain=overall['domain'];reserve=m['allocation']['conservative_rounding_reserve']
    target_deficits={d:m['allocation']['requested_domain_targets'][d]-actual_by_domain.get(d,0)for d in DOMAINS}
    need(all(0<=n<=reserve for n in target_deficits.values()),'Actual domain profile rounding loss exceeds declared bound')
    # Both sampler-state and finite exhaustion are exercised on real queue files.
    restart=M661ProfileSampler(path,allow_unqualified=True)
    for _ in range(min(137,len(restart.order))):restart.next_ref()
    state=json.loads(json.dumps(restart.state_dict()));resumed=M661ProfileSampler(path,allow_unqualified=True);resumed.load_state_dict(state)
    for _ in range(min(1000,len(restart.order)-sum(state['positions']))):need(restart.next_ref()==resumed.next_ref(),'Actual sampler Resume differs')
    exhausted=M661ProfileSampler(path,allow_unqualified=True);exhausted.positions=[len(q)for q in exhausted.queues];exhausted.emitted_targets=offset;exhausted._rebuild()
    try:exhausted.next_ref()
    except StopIteration:finite=True
    else:finite=False
    need(finite,'Sampler refilled after finite exhaustion')
    controls_pass=not(violations or whole_violations or tail_violations)
    # Only full 100K windows have the fixed micro-window concentration contract.
    full_small=[x for x in small_summary if x['full_interval']]
    return dict(passed=controls_pass,actual_unique_train_targets=offset,train_windows=emitted,
        whole_source_windows=True,no_replacement=True,profile_capacities_verified=True,independent_proportional_merge_verified=True,
        concentration_controls_passed=controls_pass,profile=m['profile'],weights=m['weights'],requested_horizon=m['allocation']['requested_horizon'],
        domain_target_deficits=target_deficits,overall={**overall,**_metrics(overall)},first100K={**first100,**_metrics(first100)},first10M={**first10,**_metrics(first10)},
        blocks10M=large_blocks,last10percent={'target_start':tail_start,**tail,**_metrics(tail)},
        micro100K_summary={'blocks':len(small_summary),'full_blocks':len(full_small),'max_swe_share':max((x['swe_share']for x in full_small),default=0),
            'max_encyclopedic_share':max((x['encyclopedic_share']for x in full_small),default=0),'max_known_series_share':max((x['max_known_series_share']for x in full_small),default=0),
            'max_family_share':max((x['max_family_share']for x in full_small),default=0),'all_microblocks_file':reference(blocks_path)if blocks_path else None},
        concentration_violations=violations,whole_profile_violations=whole_violations,last10percent_violations=tail_violations,
        quantization_tolerance={'full100K_and10M_and_tail_positions_per_aggregate':MAX_WINDOW,'whole_profile':0,'partial_last_reporting_block':'Reported but not subjected to full-block concentration cap'},
        caps_percent=CAPS,actual_sampler_Resume=True,finite_exhaustion=True,unused_source_targets_by_domain={d:m['allocation']['available_domain_targets'][d]-actual_by_domain.get(d,0)for d in DOMAINS},
        profile_source_selection_scope='Physical coordinates of whole source windows, no train tokens repeated within a profile; alternatives may share coordinates and are not additive new volume.',
        training_started=False,GPU_used=False)


class ScheduledM661ProfileCorpus:
    def __init__(self,source,profile_manifest):
        sampler=M661ProfileSampler(profile_manifest)
        need(sampler.manifest['source_manifest_sha256']==source.manifest_sha256,'Profile/source identity differs')
        self.source,self.order=source,sampler.order;self.profile=sampler.manifest['profile']
        self.manifest_sha256=hashlib.sha256((source.manifest_sha256+':'+sampler.manifest_sha256).encode()).hexdigest()
        self.seed,self.sequence_length,self.split=sampler.manifest['seed'],1024,'train'
        from training.m50_corpus import TOKENIZER_SHA256
        self.tokenizer_sha256=TOKENIZER_SHA256
        totals=Counter()
        for item in sampler.manifest['strata']:totals[item['domain']]+=item['targets']
        self.info=dict(total_actual_targets=sampler.manifest['unique_train_targets'],targets_by_domain=dict(totals),windows=len(self.order),finite_nonrepeating=True,document_local=True)
    def __len__(self):return len(self.order)
    def window(self,index):
        if type(index)is not int or not 0<=index<len(self):raise IndexError(index)
        result=self.source.window(int(self.order[index]));result['meta'].update(source_window_index=int(self.order[index]),window_index=index,m661_profile=self.profile);return result
    def source_location(self,index):
        if type(index)is not int or not 0<=index<len(self):raise IndexError(index)
        return self.source.source_location(int(self.order[index]))
    def iter_window_metadata(self):
        for index,original in enumerate(self.order):
            row=self.source.window_metadata(int(original))
            yield {**row,'window_index':index,'source_window_index':int(original),'profile':self.profile}
    def target_count_in_batch(self,index,batch_size):
        need(type(index)is int and index>=0 and type(batch_size)is int and batch_size>0,'Invalid finite profile batch cursor')
        if index*batch_size>=len(self):raise StopIteration('Finite profile exhausted')
        return sum(int(self.source_location(i)[1][2])for i in range(index*batch_size,min((index+1)*batch_size,len(self))))
    batch=M51Corpus.batch
