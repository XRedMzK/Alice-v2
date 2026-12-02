"""One versioned ordering correction: global category -> domain -> fine strata.

Every selected physical window, its byte/token count, quotas, caps and rounding
policy are copied from the completed v1 fallback selection. Only explicit flags
of the small new source cohort are replayed; no acquisition, full-source rescan,
new allocation, target generation, or threshold change is performed here.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np

from training.m66_corpus import checked, need, sha
from training.m66_sampler import _Merge
from training.m661_sampler import (BASE, ROOT, MAX_WINDOW, CAPS, PROOF_FLAGS,
    M661ProfileSampler as V1Sampler, ScheduledM661ProfileCorpus as V1Scheduled,
    AXES, _Finish, _add, _category, _labels, _metrics, _violations, readonly, reference, write_new)

KIND = "alice.m661.language-profile-index.v2"
STATE_KIND = "alice.m661.language-profile-state.v2"
V1_SELECTION_HORIZON = 1_000_000_000


def _label_truth(source, catalogue, guard):
    """Replay only the new cohort's actual source labels, retaining v1 ranks."""
    need(source.manifest_sha256 == catalogue['source_manifest_sha256'], 'Truth source differs from v1 selection source')
    db = readonly(checked(catalogue['metadata'])); summaries = []; digest = hashlib.sha256()
    windows = targets = changed_windows = changed_targets = true_swe_targets = 0
    documents, swe_documents, changed_documents = set(), set(), set()
    try:
        for number, old in enumerate(catalogue['strata']):
            if old['novelty'] != 'new':
                continue
            old_labels = {key: old[key] for key in AXES}; truth = None
            n = total = 0
            for index, count, doc_key in db.execute('SELECT source,target,doc_key FROM windows WHERE stratum=? ORDER BY source', (number,)):
                guard(); row = source.window_metadata(index); labels = _labels(row)
                need(row['doc_key'] == doc_key and row['target_count'] == count,
                     'New source physical coordinate changed during truth correction')
                need(all(labels[key] == old_labels[key] for key in AXES if key not in ('is_swe', 'is_encyclopedic')),
                     'Truth correction changes metadata beyond explicit new-source flags')
                # Independently inspect the stored source record, not the topic string.
                leaf, raw = source.source_location(index)
                encoded = leaf.connection.execute('SELECT metadata_json FROM documents WHERE doc_no=?', (int(raw[0]),)).fetchone()
                need(encoded is not None, 'Original new source record missing')
                record = json.loads(encoded[0])
                for flag in ('is_swe', 'is_encyclopedic'):
                    if flag in record:
                        need(type(record[flag]) is bool and labels[flag] == record[flag],
                             'New source runtime flags differ from literal original record booleans')
                if truth is None:
                    truth = labels
                need(labels == truth, 'One v1 fine stratum contains nonuniform corrected truth; stop without reselection')
                digest.update(json.dumps(dict(source=index, target=count, doc_key=doc_key,
                    old_flags={key:old_labels[key]for key in ('is_swe','is_encyclopedic')},
                    true_flags={key:labels[key]for key in ('is_swe','is_encyclopedic')}),sort_keys=True,separators=(',',':')).encode()+b'\n')
                n += 1; total += count; windows += 1; targets += count
                documents.add(doc_key)
                if labels['is_swe']:
                    true_swe_targets += count; swe_documents.add(doc_key)
                if any(labels[key] != old_labels[key] for key in ('is_swe', 'is_encyclopedic')):
                    changed_windows += 1; changed_targets += count; changed_documents.add(doc_key)
            need(n == old['windows'] and total == old['targets'], 'New cohort truth replay omitted source windows')
            if truth is not None:
                summaries.append(dict(catalogue_stratum=number, old_labels=old_labels, corrected_labels=truth,
                                      source_windows=n, source_targets=total))
    finally:
        db.close()
    return dict(source_windows=windows, source_documents=len(documents), source_targets=targets, changed_source_windows=changed_windows,
        changed_source_documents=len(changed_documents), corrected_new_SWE_documents=len(swe_documents),
        changed_source_targets=changed_targets, corrected_new_SWE_targets=true_swe_targets,
        source_label_replay_sha256=digest.hexdigest(), corrected_strata=summaries)


def build_label_overlay(source, catalogue_path, output, *, guard=lambda: None):
    catalogue_path = Path(catalogue_path).absolute()
    catalogue = json.loads(catalogue_path.read_text()); truth = _label_truth(source, catalogue, guard)
    manifest = dict(kind='alice.m661.new-source-label-truth-overlay.v2', passed=True,
        source_manifest=reference(source.manifest_path), v1_catalogue=reference(catalogue_path),
        source_reader_code=reference(ROOT/'training/m661_corpus.py'), **truth,
        scope='Only explicit is_swe/is_encyclopedic booleans for new cohort are corrected; physical coordinates, counts and all other labels unchanged.',
        priority_basis='Original v1 catalogue SHA/stratum IDs/canonical old labels/seeded priorities remain immutable selection basis; priorities are NOT claimed rehashed under corrected labels.',
        allocation_basis='Original v1 nominal allocation is historical; corrected actual category totals are measured anew against unchanged caps.')
    write_new(output, manifest); return Path(output)


def _write_merge(children, path, guard):
    engine = _Merge({"strata": children})
    cumulative, count, buffer = 0, 0, []
    with Path(path).open("xb") as f:
        while True:
            try:
                item = engine.next_ref()
            except StopIteration:
                break
            cumulative += item.target_count; count += 1
            buffer.append((item.source_window_index, item.target_count, cumulative))
            if len(buffer) == 8192:
                np.asarray(buffer, dtype="<i8").tofile(f); buffer.clear(); guard()
        if buffer:
            np.asarray(buffer, dtype="<i8").tofile(f)
    return dict(targets=cumulative, windows=count, queue=reference(path))


def build_reordered_profile(v1_path, output, *, label_overlay=None, guard=lambda: None):
    """Copy the v1 selection contract, write only new category queues and order."""
    v1_path = Path(v1_path).absolute()
    need(v1_path.resolve() == v1_path and v1_path.is_relative_to(BASE / "samplers-v1"),
         "Explicit original v1 selected profile required")
    old = json.loads(v1_path.read_text())
    need(old.get("kind") == "alice.m661.language-profile-index.v1"
         and old.get("split") == "train" and old["allocation"]["requested_horizon"] == V1_SELECTION_HORIZON,
         "This single ordering correction only uses the existing v1 1B selection")
    need(old["caps_percent"] == CAPS and old["quantization_max_source_window"] == MAX_WINDOW,
         "The v1 limits or quantization differ")
    for item in [*old["strata"], *old["category_strata"]]:
        checked(item["queue"])
    output = Path(output).absolute()
    need(output.resolve() == output and output.is_relative_to(BASE / "samplers-v2")
         and not output.exists(), "New versioned v2 profile output required")
    output.mkdir(parents=True)
    fine = [dict(item) for item in old['strata']]
    if label_overlay is not None:
        overlay = json.loads(Path(label_overlay).read_text())
        need(overlay.get('passed')is True and overlay['v1_catalogue'] == old['catalogue'], 'Flag truth overlay does not bind original v1 catalogue')
        by_number = {item['catalogue_stratum']:item for item in overlay['corrected_strata']}
        for item in fine:
            correction = by_number.get(item['catalogue_stratum'])
            if correction:
                need(all(item[key] == correction['old_labels'][key] for key in AXES), 'Fine source labels differ from original frozen catalogue')
                for flag in ('is_swe','is_encyclopedic'):
                    item[flag] = correction['corrected_labels'][flag]
    category_domains=[]
    for category in('other','encyclopedic','swe'):
        for domain in('ru','en','code'):
            children=[item for item in fine if item['domain']==domain and _category(item)==category]
            if not children:continue
            entry=_write_merge(children,output/('category-domain-'+category+'-'+domain+'.i64'),guard)
            entry.update(domain=domain,category=category,
                tie=hashlib.sha256((str(old['seed'])+':category:'+domain+':'+category).encode()).hexdigest())
            category_domains.append(entry)
    globals_ = []
    for category in ("other", "encyclopedic", "swe"):
        guard()
        children = [s for s in category_domains if s["category"] == category]
        if not children:
            continue
        entry = _write_merge(children, output / ("global-category-" + category + ".i64"), guard)
        entry.update(category=category,
            tie=hashlib.sha256((str(old["seed"]) + ":global-category:" + category).encode()).hexdigest())
        globals_.append(entry)
    # All provenance/capacity fields and fine leaf references remain literal.
    manifest = {k: old[k] for k in ("split", "profile", "weights", "seed", "source_manifest_sha256",
        "source_windows", "source_targets", "catalogue", "train_windows", "unique_train_targets",
        "caps_percent", "allocation", "whole_windows", "no_replacement",
        "quantization_max_source_window", "model_training")}
    manifest.update(kind=KIND, qualified=False, v1_selection=reference(v1_path),
        strata=fine, label_overlay=reference(label_overlay)if label_overlay is not None else None,
        category_domain_strata=category_domains, global_category_strata=globals_,
        selected_physical_positions_unchanged=True,
        merge="Unchanged M66 rational finish: fine queues -> domain within category -> global category -> whole profile",
        ordering_correction_scope="One fixed v2 ordering correction plus literal new-source flag truth; no new horizons, allocations, caps, tolerances, source decisions or selected coordinates")
    engine = _Merge({"strata": globals_}); order = output / "all-windows.u64"; buffer = []
    with order.open("xb") as f:
        while True:
            try:
                item = engine.next_ref()
            except StopIteration:
                break
            buffer.append(item.source_window_index)
            if len(buffer) == 8192:
                np.asarray(buffer, dtype="<u8").tofile(f); buffer.clear(); guard()
        if buffer:
            np.asarray(buffer, dtype="<u8").tofile(f)
    manifest["order"] = {**reference(order), "dtype": "<u8", "count": old["train_windows"]}
    path = output / "pending_manifest.json"; write_new(path, manifest)
    return path


class M661ProfileSamplerV2(V1Sampler):
    def __init__(self, path, *, allow_unqualified=False):
        path = Path(path).absolute()
        need(path.resolve() == path and path.is_relative_to(BASE / "samplers-v2"),
             "M661 v2 profile namespace required")
        self.manifest_path, self.manifest_sha256 = path, sha(path)
        manifest = json.loads(path.read_text())
        need(manifest.get("kind") == KIND and manifest.get("split") == "train", "V2 profile kind/role differs")
        if manifest.get("qualified") is not True:
            need(allow_unqualified, "Pending v2 profile requires explicit audit-only access")
        else:
            proof = json.loads(checked(manifest["qualification"]).read_text())
            pending = json.loads(checked(proof["pending_manifest"]).read_text())
            pending.update(qualified=True, qualification=manifest["qualification"])
            need(proof.get("passed") is True and pending == manifest
                 and all(proof.get(flag) is True for flag in PROOF_FLAGS)
                 and proof.get("selected_physical_positions_unchanged") is True
                 and proof.get("public_sampler_full_traversal") is True,
                 "V2 independent proof does not bind this exact complete profile")
            need(proof["actual_unique_train_targets"] == manifest["unique_train_targets"]
                 and proof["train_windows"] == manifest["train_windows"], "V2 proof capacity differs")
        self.profile_manifest = manifest
        runtime = {**manifest, "leaf_strata": manifest["strata"], "strata": manifest["global_category_strata"]}
        _Merge.__init__(self, runtime)
        entry = manifest["order"]; order = checked(entry)
        need(entry["dtype"] == "<u8" and entry["count"] == manifest["train_windows"]
             and order.stat().st_size == 8 * entry["count"], "V2 frozen order shape differs")
        self.order = np.memmap(order, mode="r", dtype="<u8", shape=(entry["count"],))

    def state_dict(self):
        return dict(kind=STATE_KIND, manifest_sha256=self.manifest_sha256,
            source_manifest_sha256=self.manifest["source_manifest_sha256"], profile=self.manifest["profile"],
            positions=list(self.positions), emitted_targets=self.emitted_targets)


def _verify_merge(queue, children, child_queues, guard):
    heap, positions = [], [0] * len(children)
    for i, (item, child) in enumerate(zip(children, child_queues)):
        heapq.heappush(heap, _Finish(int(child[0, 2]), item["targets"], item["tie"], i))
    cumulative, count = 0, 0
    while heap:
        current = heapq.heappop(heap); i = current.stratum; child = child_queues[i]
        source, targets, _ = map(int, child[positions[i]])
        cumulative += targets
        need(count < len(queue) and np.array_equal(queue[count], np.asarray((source, targets, cumulative))),
             "V2 intermediate queue differs from independent integer cross-product merge")
        count += 1; positions[i] += 1
        if positions[i] < len(child):
            item = children[i]
            heapq.heappush(heap, _Finish(int(child[positions[i], 2]), item["targets"], item["tie"], i))
        if count % 8192 == 0:
            guard()
    need(count == len(queue), "V2 intermediate queue omits original selected windows")


def audit_reordered_profile(path, *, blocks_path=None, source=None, guard=lambda: None):
    sampler = M661ProfileSamplerV2(path, allow_unqualified=True); manifest = sampler.profile_manifest
    old = json.loads(checked(manifest["v1_selection"]).read_text())
    same = ("split", "profile", "weights", "seed", "source_manifest_sha256", "source_windows", "source_targets",
        "catalogue", "train_windows", "unique_train_targets", "caps_percent", "allocation",
        "whole_windows", "no_replacement", "quantization_max_source_window", "model_training")
    need(all(manifest[key] == old[key] for key in same), "V2 changes selection/capacity rather than ordering only")
    catalogue = json.loads(checked(manifest["catalogue"]).read_text())
    corrections={};truth_replay=None
    if manifest.get('label_overlay')is not None:
        need(source is not None,'Actual qualified source is required to audit corrected label truth')
        overlay=json.loads(checked(manifest['label_overlay']).read_text())
        need(overlay.get('passed')is True and overlay['v1_catalogue']==manifest['catalogue']and overlay['source_manifest']['sha256']==manifest['source_manifest_sha256'],
             'Label overlay source/catalogue binding differs')
        checked(overlay['source_reader_code']);truth_replay=_label_truth(source,catalogue,guard)
        need(all(overlay[key]==value for key,value in truth_replay.items()),'Independent new-source truth replay differs from overlay')
        corrections={item['catalogue_stratum']:item for item in overlay['corrected_strata']}
    need(len(manifest['strata'])==len(old['strata']),'V2 changed the selected fine queue partition')
    for actual,previous in zip(manifest['strata'],old['strata']):
        expected=dict(previous);correction=corrections.get(previous['catalogue_stratum'])
        if correction:
            for flag in('is_swe','is_encyclopedic'):expected[flag]=correction['corrected_labels'][flag]
        need(actual==expected,'V2 changes selection/capacity or nonflag labels rather than the authorized correction')
    db = readonly(checked(catalogue["metadata"]))
    fine = manifest["strata"]; queues = []; source_stratum = np.full(manifest["source_windows"], -1, dtype="<i4")
    try:
        for number, item in enumerate(fine):
            guard(); queue = np.memmap(checked(item["queue"]), mode="r", dtype="<i8", shape=(item["windows"], 3)); queues.append(queue)
            expected, cumulative = [], 0
            for source, count in db.execute("SELECT source,target FROM windows WHERE stratum=? ORDER BY priority,source", (item["catalogue_stratum"],)):
                if cumulative + count <= item["nominal_target_quota"]:
                    cumulative += count; expected.append((source, count, cumulative))
                if cumulative == item["nominal_target_quota"]:
                    break
            need(np.array_equal(np.asarray(expected, dtype="<i8"), queue)
                 and cumulative == item["targets"], "V2 leaf selected coordinates differ from exact v1 whole-window selection")
            need(np.all((queue[:, 0] >= 0) & (queue[:, 0] < manifest["source_windows"]))
                 and np.all(source_stratum[queue[:, 0]] == -1), "V2 leaves repeat or escape original physical coordinates")
            source_stratum[queue[:, 0]] = number
    finally:
        db.close()
    category_domains = []
    for item in manifest["category_domain_strata"]:
        queue = np.memmap(checked(item["queue"]), mode="r", dtype="<i8", shape=(item["windows"], 3)); category_domains.append(queue)
        matches = [i for i, leaf in enumerate(fine) if leaf["domain"] == item["domain"] and _category(leaf) == item["category"]]
        _verify_merge(queue, [fine[i] for i in matches], [queues[i] for i in matches], guard)
    for category_number, queue in enumerate(sampler.queues):
        item = manifest["global_category_strata"][category_number]
        matches = [i for i, child in enumerate(manifest["category_domain_strata"]) if child["category"] == item["category"]]
        _verify_merge(queue, [manifest["category_domain_strata"][i] for i in matches], [category_domains[i] for i in matches], guard)
    heap, positions = [], [0] * len(sampler.queues)
    for i, queue in enumerate(sampler.queues):
        item = manifest["global_category_strata"][i]
        heapq.heappush(heap, _Finish(int(queue[0, 2]), item["targets"], item["tie"], i))
    seen = np.zeros(manifest["source_windows"], dtype=np.bool_)
    overall, tail, first100, first10, small, large = {}, {}, {}, {}, {}, {}
    offset, emitted = 0, 0; tail_start = 9 * manifest["unique_train_targets"] // 10
    micro, blocks10, violations = [], [], []
    output = gzip.open(Path(blocks_path), "xt", encoding="utf-8") if blocks_path else None

    def finish(number, bucket, interval):
        full = bucket["targets"] == interval; measures = _metrics(bucket)
        problems = _violations(bucket, quantized=True) if full else []
        if problems:
            violations.append(dict(interval=interval, target_start=number * interval, reasons=problems))
        record = {"target_start": number * interval, "full_interval": full, **measures}
        if interval == 100_000:
            micro.append(record)
            if output:
                output.write(json.dumps(record, sort_keys=True) + "\n")
        else:
            blocks10.append({"target_start": number * interval, **bucket, **measures})

    try:
        while heap:
            if emitted % 8192 == 0:
                guard()
            current = heapq.heappop(heap); i = current.stratum; queue = sampler.queues[i]
            source, count, _ = map(int, queue[positions[i]])
            need(0 <= source < manifest["source_windows"] and source_stratum[source] >= 0
                 and not seen[source] and int(sampler.order[emitted]) == source,
                 "V2 order repeats/omits a selected source or differs from independent category-first merge")
            seen[source] = True; labels = fine[int(source_stratum[source])]; end = offset + count
            _add(overall, labels, count)
            if end > tail_start:
                _add(tail, labels, end - max(tail_start, offset))
            if offset < 100_000:
                _add(first100, labels, min(end, 100_000) - offset)
            if offset < 10_000_000:
                _add(first10, labels, min(end, 10_000_000) - offset)
            for interval, buckets in ((100_000, small), (10_000_000, large)):
                cursor = offset
                while cursor < end:
                    number = cursor // interval; size = min(end, (number + 1) * interval) - cursor
                    _add(buckets.setdefault(number, {}), labels, size); cursor += size
                    if cursor == (number + 1) * interval:
                        finish(number, buckets.pop(number), interval)
            offset = end; emitted += 1; positions[i] += 1
            if positions[i] < len(queue):
                item = manifest["global_category_strata"][i]
                heapq.heappush(heap, _Finish(int(queue[positions[i], 2]), item["targets"], item["tie"], i))
        for number, bucket in small.items():
            finish(number, bucket, 100_000)
        for number, bucket in large.items():
            finish(number, bucket, 10_000_000)
    finally:
        if output:
            output.close()
    need(emitted == len(sampler.order) == manifest["train_windows"] and offset == manifest["unique_train_targets"],
         "V2 independent full traversal capacity differs")
    need(np.array_equal(seen, source_stratum >= 0), "V2 order is not the exact selected physical coordinate set")
    # Exercise the public production sampler from its real initial state to end.
    public_targets = 0
    for index in range(len(sampler.order)):
        if index % 8192 == 0:
            guard()
        item = sampler.next_ref()
        need(item.source_window_index == int(sampler.order[index]), "Public v2 next_ref differs from frozen order")
        public_targets += item.target_count
    need(public_targets == offset and sampler.emitted_targets == offset, "Public full traversal lost labels")
    try:
        sampler.next_ref()
    except StopIteration:
        finite = True
    else:
        finite = False
    need(finite, "Public v2 sampler repeats after its actual final row")
    first = M661ProfileSamplerV2(path, allow_unqualified=True)
    for _ in range(min(137, len(first.order))):
        first.next_ref()
    state = json.loads(json.dumps(first.state_dict())); resumed = M661ProfileSamplerV2(path, allow_unqualified=True); resumed.load_state_dict(state)
    for _ in range(min(1000, len(first.order) - sum(state["positions"]))):
        need(first.next_ref() == resumed.next_ref(), "V2 sampler Resume differs")
    whole_problems = _violations(overall, quantized=False); tail_problems = _violations(tail, quantized=True)
    deficits = {domain: manifest["allocation"]["requested_domain_targets"][domain] - overall["domain"].get(domain, 0) for domain in ("ru", "en", "code")}
    need(all(0 <= value <= manifest["allocation"]["conservative_rounding_reserve"] for value in deficits.values()),
         "V2 actual language ratios changed beyond the unchanged v1 whole-window bound")
    passed = not (violations or whole_problems or tail_problems)
    complete_micro = [record for record in micro if record["full_interval"]]
    return dict(passed=passed, actual_unique_train_targets=offset, train_windows=emitted,
        whole_source_windows=True, no_replacement=True, profile_capacities_verified=True,
        independent_proportional_merge_verified=True, concentration_controls_passed=passed,
        selected_physical_positions_unchanged=True, public_sampler_full_traversal=True,
        actual_sampler_Resume=True, finite_exhaustion=True, profile=manifest["profile"], weights=manifest["weights"],
        requested_horizon=manifest["allocation"]["requested_horizon"], v1_selection=manifest["v1_selection"],
        domain_target_deficits=deficits, overall={**overall, **_metrics(overall)},
        first100K={**first100, **_metrics(first100)}, first10M={**first10, **_metrics(first10)}, blocks10M=blocks10,
        last10percent={"target_start": tail_start, **tail, **_metrics(tail)},
        micro100K_summary=dict(blocks=len(micro), full_blocks=len(complete_micro),
            max_swe_share=max((r["swe_share"] for r in complete_micro), default=0),
            max_encyclopedic_share=max((r["encyclopedic_share"] for r in complete_micro), default=0),
            max_known_series_share=max((r["max_known_series_share"] for r in complete_micro), default=0),
            max_family_share=max((r["max_family_share"] for r in complete_micro), default=0),
            all_microblocks_file=reference(blocks_path) if blocks_path else None),
        concentration_violations=violations, whole_profile_violations=whole_problems,
        last10percent_violations=tail_problems,
        quantization_tolerance=dict(full100K_and10M_and_tail_positions_per_aggregate=MAX_WINDOW, whole_profile=0,
            partial_last_reporting_block="Reported but not subjected to full-block concentration cap"),
        caps_percent=CAPS,
        unused_source_targets_by_domain={d: manifest["allocation"]["available_domain_targets"][d] - overall["domain"].get(d, 0) for d in ("ru", "en", "code")},
        public_full_traversal_scope="Public next_ref from real zero positions through every selected window and then StopIteration; no end-state cursor injection",
        corrected_new_source_flag_truth=truth_replay, label_overlay=manifest.get('label_overlay'),
        selected_new_SWE_targets=sum(item['targets']for item in fine if item['novelty']=='new'and item['is_swe']),
        selected_corrected_flag_targets=sum(item['targets']for item in fine
            if item['catalogue_stratum']in corrections and any(corrections[item['catalogue_stratum']]['old_labels'][flag]!=item[flag]
                for flag in('is_swe','is_encyclopedic'))),
        correction_scope="Ordering and explicit new-source flag truth only; identical v1 fallback1B leaf rows/coordinates/capacities/caps/tolerance; original old-label seeded rank basis retained", training_started=False, GPU_used=False)


class ScheduledM661ProfileCorpusV2(V1Scheduled):
    def __init__(self, source, profile_manifest):
        sampler = M661ProfileSamplerV2(profile_manifest)
        need(sampler.manifest["source_manifest_sha256"] == source.manifest_sha256, "V2 profile/source identity differs")
        self.source, self.order, self.profile = source, sampler.order, sampler.manifest["profile"]
        self.manifest_sha256 = hashlib.sha256((source.manifest_sha256 + ":" + sampler.manifest_sha256).encode()).hexdigest()
        self.seed, self.sequence_length, self.split = sampler.manifest["seed"], 1024, "train"
        from training.m50_corpus import TOKENIZER_SHA256
        self.tokenizer_sha256 = TOKENIZER_SHA256
        totals = Counter()
        for leaf in sampler.manifest["leaf_strata"]:
            totals[leaf["domain"]] += leaf["targets"]
        self.info = dict(total_actual_targets=sampler.manifest["unique_train_targets"], targets_by_domain=dict(totals),
            windows=len(self.order), finite_nonrepeating=True, document_local=True)


# Stable factory names, with the v2 module/version carrying the distinction.
M661ProfileSampler = M661ProfileSamplerV2
ScheduledM661ProfileCorpus = ScheduledM661ProfileCorpusV2
