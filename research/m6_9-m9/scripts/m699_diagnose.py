"""Replay fixed M6.9.8 checkpoints to separate retrieval from output competition."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from scripts.m696_diagnose import case_from_row, gpu_generations, legacy_score, read_jsonl, token_spans
from scripts.m697_diagnose import edit_distance, prefix_length
from training.m52_generation import ByteLevelCodec
from training.m68_data import encode_document
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m698_panels import _case, _FORMS
from training.m69_grounding import _MISSING, _words, suite_sha256


ARCHIVE = ROOT / 'experiments/m6_9_8'
OUTPUT = ROOT / 'experiments/m6_9_9'
CONFIG = ROOT / 'configs/m6_9_8/experiment_v1.json'
SEEDS = (69411, 69423, 69637)
GEOMETRY = (16, 256)
PANEL = 'dev'
LIMIT = 16
FAMILY = ('ru-1bpe', 'en-novel-simple', 'hard-key', 'missing-key')
INTERVENTIONS_PER_CELL = 10


def fresh(path):
    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(OUTPUT) or path == OUTPUT or path.exists():
        raise ValueError('Choose a fresh local M6.9.9 diagnostic destination')
    return path


def artifact_paths():
    config = read(CONFIG)
    freeze_path = ARCHIVE / 'freeze-v1.json'
    freeze = read(freeze_path)
    selected = read(ARCHIVE / 'selection-v1.json')
    final = read(ARCHIVE / 'final-v1.json')
    if (selected['freeze'] != ref(freeze_path) or final['criteria']['promotion'] != 'FAIL'
            or final['held']['status'] != 'CLOSED_DEV_GATE'):
        raise ValueError('M6.9.8 control archive differs')
    dev = freeze['suites']['dev']
    panel = read(checked_ref(dev['cases_file']))
    if (suite_sha256(tuple(case_from_row(row) for row in panel['cases'])) != dev['sha256']
            or digest(panel['metadata']) != dev['metadata_sha256']):
        raise ValueError('Open diagnostic panel identity differs')
    return config, freeze, selected, final, panel


def paired_rows(selected, final, panel, seed):
    archive = {}
    endpoints = {}
    for arm in ('D0', 'D1'):
        name = f'{arm}-{seed}'
        endpoint = selected['endpoints'][name]
        if (final['checkpoints'][name] != endpoint['checkpoint'] or endpoint['verification']['status'] != 'PASS'
                or read(checked_ref(endpoint['receipt']))['checkpoint'] != endpoint['checkpoint']):
            raise ValueError(f'Checkpoint provenance differs at {name}')
        readout = read(checked_ref(endpoint['readout']))
        pin = readout['grounding']['records']
        archive[arm] = read_jsonl(pin)
        endpoints[arm] = {**endpoint, 'raw_development': pin}
    archived_cases = [case_from_row(row) for row in panel['cases']]
    if any([case_from_row(row) for row in rows] != archived_cases for rows in archive.values()):
        raise ValueError(f'Archive diverges from the sealed open development order for {seed}')
    return archive, endpoints


def selection(archive, metadata, seed):
    """All focal pair flips or affected rows get B, stratified matched rows get C."""
    scores = defaultdict(lambda: [True, True])
    left_right = list(zip(archive['D0'], archive['D1'], strict=True))
    for left, right in left_right:
        if left['view'] == '4_verified':
            flags = scores[left['group_id']]
            flags[0] &= left['score']['full_answer_correct']
            flags[1] &= right['score']['full_answer_correct']
    by_index, sampled = {}, defaultdict(list)
    for index, (left, right) in enumerate(left_right):
        cell = metadata[left['group_id']]
        l, r = (row['score']['full_answer_correct'] for row in (left, right))
        direction = ('gain' if r else 'loss') if l != r else ('both-correct' if l else 'both-fail')
        family = None
        if left['view'] == 'absent':
            if l != r or any(row['attribution']['wrong_neighbor'] for row in (left, right)):
                family = 'missing-key'
        elif left['view'] == '4_verified':
            if cell['lexical_sampling_stratum'] == 'ru/1/novel_simple' and (
                    l != r or len(set(scores[left['group_id']])) == 2):
                family = 'ru-1bpe'
            elif cell['language'] == 'en' and cell['type_condition'] == 'novel_simple' and l != r:
                family = 'en-novel-simple'
            elif cell['diagnostic_subset'] == 'hard_key' and l != r:
                family = 'hard-key'
        if direction == 'both-correct' and family is None:
            if left['view'] == 'absent':
                family = 'missing-key'
            elif left['view'] == '4_verified':
                if cell['lexical_sampling_stratum'] == 'ru/1/novel_simple':
                    family = 'ru-1bpe'
                elif cell['language'] == 'en' and cell['type_condition'] == 'novel_simple':
                    family = 'en-novel-simple'
                elif cell['diagnostic_subset'] == 'hard_key':
                    family = 'hard-key'
            if family is not None:
                sampled[family, 'extra-controls', cell['language']].append(index)
        elif family is not None:
            by_index[index] = (family, direction)
            sampled[family, direction, cell['language']].append(index)

    def rank(index):
        return sha256(f'{seed}\0{left_right[index][0]["case_id"]}'.encode()).digest()

    c = set()
    for (family, direction, _), indices in sampled.items():
        ranked = sorted(indices, key=rank)
        if direction == 'extra-controls':
            for index in ranked[:3]:
                by_index[index] = (family, 'both-correct-control')
                c.add(index)
        else:
            c.update(ranked[:INTERVENTIONS_PER_CELL])
    return by_index, c


def render(case, label, *, facts=None, query=None):
    facts = case.facts if facts is None else tuple(facts)
    query = case.query_key if query is None else query
    new = _case(case.split, case.group_id, case.language, case.key_kind == 'opaque_identifier',
                facts, query, case.key_slot, case.view)
    return replace(new, case_id=case.case_id if label is None else f'{case.case_id}::{label}')


def compare_tokens(query, other, encode):
    q, k = encode(query), encode(other)
    return {'character_edit_distance': edit_distance(query.casefold(), other.casefold()),
            'character_prefix': prefix_length(query.casefold(), other.casefold()),
            'key_bpe_edit_distance': edit_distance(q, k), 'key_bpe_prefix': prefix_length(q, k), 'key_bpe_ids': k}


def variants(case, encode, pool):
    facts = case.facts
    present = case.position is not None
    neighbors = [index for index, (key, _) in enumerate(facts) if key != case.query_key]
    nearest = min(neighbors, key=lambda i: (edit_distance(case.query_key.casefold(), facts[i][0].casefold()),
                                          edit_distance(encode(case.query_key), encode(facts[i][0])), i))
    neighbor_key, neighbor_value = facts[nearest]
    output = {'reverse': render(case, 'reverse', facts=facts[::-1]),
              'query_swap': render(case, 'query_swap', query=neighbor_key),
              'irrelevant_isolation': render(case, 'irrelevant_isolation', facts=(facts[nearest],))}
    if present:
        output['target_isolation'] = render(case, 'target_isolation', facts=(facts[case.position],))
        other = case.position
    else:
        other = next(i for i in range(len(facts)) if i != nearest)
        output['empty_context'] = render(case, 'empty_context', facts=())
    exchanged = {other: neighbor_value, nearest: facts[other][1]}
    output['value_swap'] = render(case, 'value_swap', facts=tuple(
        (key, exchanged.get(i, value)) for i, (key, value) in enumerate(facts)))
    used = {_words(v) for _, v in facts}
    positions = [(nearest, 'replace_irrelevant')]
    if present:
        positions.append((other, 'replace_target'))
    for position, name in positions:
        previous = facts[position][1]
        before = len(encode(previous))
        replacement = next((v for v in pool if len(encode(v)) == before and _words(v) not in used), None)
        if replacement is not None:
            output[name] = render(case, name, facts=tuple(
                (key, replacement if i == position else value) for i, (key, value) in enumerate(facts)))
    return output


def candidate_values(case, external=()):
    items = {value: ('correct' if key == case.query_key else 'neighbor') for key, value in case.facts}
    items[_MISSING[case.language]] = 'refusal'
    for value in external:
        if value.strip() and not any(_words(value) == _words(cand) for cand in items):
            items.setdefault(value.strip(), 'external-generated')
    return items


def teacher(model, tokenizer, jobs, check):
    import torch
    from training.m68_inference import full_prefix

    outputs = {}
    for offset in range(0, len(jobs), GEOMETRY[0]):
        current = jobs[offset:offset + GEOMETRY[0]]
        inputs = torch.full(GEOMETRY, tokenizer.pad_token_id, dtype=torch.long, device='cuda')
        positions, batch_rows, target_tokens, greedy = [], [], [], []
        lengths = []
        for index, (case, target) in enumerate(current):
            doc = encode_document(tokenizer, replace(case, answer=target).messages)
            packed = doc['input_ids'].tolist()
            start = doc['prompt_tokens'] - 1
            labels = doc['labels'][start:].tolist()
            if len(labels) < 2 or len(packed) > GEOMETRY[1] or labels[-1] != tokenizer.eos_token_id:
                raise ValueError(f'Invalid candidate tokenization for {case.case_id}/{target}')
            positions.extend(range(start, start + len(labels)))
            batch_rows.extend([index] * len(labels))
            target_tokens.extend(labels)
            greedy.append((index, start))
            lengths.append(len(labels))
            inputs[index, :len(packed)] = torch.as_tensor(packed, device='cuda')
        check()
        logits = full_prefix(model, inputs, dispatch='chunk', precision='bf16')
        site = logits[batch_rows, positions].float()
        targets = torch.as_tensor(target_tokens, device='cuda')
        logp = site.log_softmax(-1).gather(1, targets[:, None]).squeeze(1).tolist()
        allowed = site.clone()
        allowed[:, [0, 1, 3, 4, 5]] = -torch.inf
        allowed_logp = allowed.log_softmax(-1).gather(1, targets[:, None]).squeeze(1).tolist()
        raw_first = logits[[i for i, _ in greedy], [p for _, p in greedy]].float()
        raw_first[:, [0, 1, 3, 4, 5]] = -torch.inf
        top = raw_first.log_softmax(-1).topk(5)
        top_ids, top_vals = top.indices.tolist(), top.values.tolist()
        cursor = 0
        for ((case, target), n, ids, probability) in zip(current, lengths, top_ids, top_vals, strict=True):
            tok, p, a = (array[cursor:cursor + n] for array in (target_tokens, logp, allowed_logp))
            outputs[case.prompt, target] = {'response_ids': tok[:-1], 'first_token_logp': p[0],
                'first_token_logp_allowed': a[0], 'value_token_logp': p[:-1], 'value_sum_logp': sum(p[:-1]),
                'value_mean_logp': sum(p[:-1]) / (n - 1), 'eos_logp': p[-1], 'sequence_sum_logp': sum(p),
                'sequence_mean_logp': sum(p) / n, 'unrestricted_greedy_allowed_top5': list(zip(ids, probability))}
            cursor += n
        del logits
    return outputs


def boundary(case, doc, tokenizer, codec):
    _, pattern, _ = _FORMS[case.split][case.language]
    ids = doc['input_ids'][:doc['prompt_tokens']].tolist()
    spans = token_spans(codec, ids)
    literal = codec.literal_bytes(ids)
    records = []
    for index, (key, value) in enumerate(case.facts):
        record = pattern.format(key=key, value=value)
        offset = doc['prompt'].index(record) + pattern.format(key=key, value='§§').index('§§')
        start = len(doc['prompt'][:offset].encode())
        end = start + len(value.encode())
        tokens = [item['id'] for item in spans if item['byte_start'] < end and item['byte_end'] > start]
        answer = encode_document(tokenizer, replace(case, answer=value).messages)
        target = answer['labels'][answer['prompt_tokens'] - 1:-1].tolist()
        if literal[start:end] != value.encode() or not tokens:
            raise ValueError(f'Prompt value boundary does not round-trip for {case.case_id}/{key}')
        records.append({'key': key, 'value': value, 'position': index, 'prompt_value_ids': tokens,
                        'response_value_ids': target, 'identical_ids': tokens == target,
                        'byte_span': [start, end], 'key_similarity': compare_tokens(
                            case.query_key, key, tokenizer.encode_user_text)})
    return records


def rankings(case, scored):
    target = case.answer
    answers = {item['value']: item for item in scored}
    rivals = [item for item in scored if item['value'] != target and item['role'] != 'external-generated']
    metrics = ('first_token_logp', 'value_mean_logp', 'sequence_sum_logp', 'sequence_mean_logp')
    output = {}
    for metric in metrics:
        nearest = max(rivals, key=lambda item: item[metric], default=None)
        external = max((item for item in scored if item['role'] == 'external-generated'),
                       key=lambda item: item[metric], default=None)
        value = answers[target][metric]
        output[metric] = {'correct_strict_winner': nearest is None or value > nearest[metric],
                          'nearest_competitor': None if nearest is None else nearest['value'],
                          'margin': None if nearest is None else value - nearest[metric],
                          'external_competitor': None if external is None else external['value'],
                          'external_margin': None if external is None else value - external[metric]}
    return output


def measure(model, tokenizer, codec, archive, selected, controls, check, frequencies, pool):
    encode = lru_cache(maxsize=None)(tokenizer.encode_user_text)
    jobs, prompts, prepared = {}, {}, []
    for index, (family, direction) in selected.items():
        original, other = archive[0][index], archive[1][index]
        case = case_from_row(original)
        doc = encode_document(tokenizer, case.messages)
        if (render(case, None) != case or doc['input_ids'][:doc['prompt_tokens']].tolist() != original['prompt_ids']
                or legacy_score(case, original['text']) != original['score']):
            raise ValueError(f'Archived free generation or original prompt differs at {case.case_id}')
        states = {'original': case}
        if index in controls:
            states.update(variants(case, encode, pool[case.language]))
        table = {}
        for name, current in states.items():
            external = (original['text'], other['text'])
            values = candidate_values(current, external if name == 'original' else ())
            for value in values:
                jobs[current.prompt, value] = (current, value)
            if name != 'original':
                variant = encode_document(tokenizer, current.messages)
                prompts[current.prompt] = variant['input_ids'][:variant['prompt_tokens']].tolist()
            table[name] = (current, values)
        prepared.append((original, family, direction, boundary(case, doc, tokenizer, codec), table))
    scores = teacher(model, tokenizer, list(jobs.values()), check)
    free = gpu_generations(model, tokenizer, codec, list(prompts.items()), check)
    cohort = []
    for archived, family, direction, spans, table in prepared:
        interventions = {}
        for name, (case, values) in table.items():
            candidates = [{'value': value, 'role': role, 'synthetic': {
                key: frequencies[key][case.language].get(' '.join(_words(value)), 0) for key in ('inputs', 'targets')},
                **scores[case.prompt, value]} for value, role in values.items()]
            generation = archived if name == 'original' else free[case.prompt]
            interventions[name] = {'case': asdict(case), 'candidates': candidates,
                    'rank': rankings(case, candidates),
                    'free': {k: generation[k] for k in ('text', 'token_ids', 'stop_reason')},
                    'score': legacy_score(case, generation['text'])}
        cohort.append({'case_id': archived['case_id'], 'family': family, 'paired_direction': direction,
                       'first_token_error': archived['first_token_error_kind'], 'attribution': archived['attribution'],
                       'prompt_record_spans': spans, 'interventions': interventions})
    return cohort


def summary(traces):
    bins = defaultdict(Counter)
    for row in traces:
        source = row['interventions']['original']
        ref = next(item for item in source['candidates'] if item['value'] == source['case']['answer'])
        first = len(ref['response_ids']) == 1
        metric = 'first_token_logp' if first else 'sequence_sum_logp'
        free = source['score']['full_answer_correct']
        record = source['rank'][metric]
        for name in (row['family'], f'{row["family"]}/{row["paired_direction"]}'):
            count = bins[name]
            count['cases'] += 1
            count['free_correct'] += free
            count['candidate_correct_strict'] += record['correct_strict_winner']
            count['candidate_correct_strict_on_free_errors'] += (not free and record['correct_strict_winner'])
            count['candidate_tie_on_free_errors'] += (not free and record['margin'] == 0)
            count['neighbor_primary_on_free_errors'] += (not free and record['margin'] < 0 and any(
                item['value'] == record['nearest_competitor'] and item['role'] == 'neighbor' for item in source['candidates']))
            count['value_spans_with_distinct_prompt_bpe'] += sum(not s['identical_ids'] for s in row['prompt_record_spans'])
            count['value_spans'] += len(row['prompt_record_spans'])
            count['first_token_mismatch_on_free_errors'] += (not free and source['free']['token_ids'][:1] != ref['response_ids'][:1])
            for label, item in row['interventions'].items():
                if label == 'original':
                    continue
                count[f'{label}_cases'] += 1
                count[f'{label}_free_correct'] += item['score']['full_answer_correct']
                count[f'{label}_rescued_free_errors'] += item['score']['full_answer_correct'] and not free
    return dict(bins)



def development_probes(model, tokenizer, cases, check, *, count=48):
    """Small fixed subset with one case per group and equal language quotas."""
    if count < 12 or count % 12:
        raise ValueError('Diagnostic sample count must be divisible by 12 and at least 12')
    strata = defaultdict(dict)
    for case in cases:
        if case.view not in ('absent', '4_verified'):
            continue
        kind = 'absent' if case.view == 'absent' else (
            'one-bpe' if len(tokenizer.encode_user_text(case.answer)) == 1 else 'multi-bpe')
        strata[case.language, kind].setdefault(case.group_id, case)
    selected, used_groups = [], set()
    for language in ('ru', 'en'):
        for kind in ('one-bpe', 'multi-bpe', 'absent'):
            choices = sorted(strata[language, kind].values(), key=lambda case: sha256(case.case_id.encode()).digest())
            available = [case for case in choices if case.group_id not in used_groups][:count // 6]
            if len(available) != count // 6:
                raise ValueError(f'Insufficient fresh diagnostic sample for {language}/{kind}')
            used_groups.update(case.group_id for case in available)
            selected.extend((language, kind, case) for case in available)
    from training.m691_data import BindingCase

    def isolate(case, label, facts):
        if case.context + '\n' not in case.prompt:
            raise ValueError(f'Cannot locate the full rendered context in {case.case_id}')
        removed = set(case.facts) - set(facts)
        lines = case.context.splitlines(keepends=True)
        record_lines = {key: [line for line in lines if key in line and value in line]
                        for key, value in case.facts}
        if any(len(matches) != 1 for matches in record_lines.values()):
            raise ValueError(f'Record lines are ambiguous for diagnostic isolation at {case.case_id}')
        hide = {record_lines[key][0] for key, _ in removed}
        context = ''.join(line for line in lines if line not in hide).strip()
        prompt = case.prompt.replace(case.context, context, 1)
        new_answer = dict(facts).get(case.query_key, _MISSING[case.language])
        return replace(case, case_id=f'{case.case_id}::{label}', facts=tuple(facts), context=context, prompt=prompt,
                       position=0 if case.query_key in dict(facts) else None, answer=new_answer)

    probes, jobs, docs = [], {}, {}
    for language, kind, case in selected:
        if not isinstance(case, BindingCase):
            raise TypeError('Development diagnostic expects BindingCase rows')
        contenders = candidate_values(case)
        jobs.update({(case.prompt, value): (case, value) for value in contenders})
        expected = () if kind == 'absent' else ((case.query_key, dict(case.facts)[case.query_key]),)
        controls = [item for item in case.facts if item[0] != case.query_key]
        irrelevant = min(controls, key=lambda item: edit_distance(case.query_key.casefold(), item[0].casefold()))
        alternatives = {'target_isolation' if expected else 'empty_context': isolate(case, 'target', expected),
                        'irrelevant_isolation': isolate(case, 'negative', (irrelevant,))}
        for variant in (case, *alternatives.values()):
            doc = encode_document(tokenizer, variant.messages)
            docs[variant.prompt] = doc['input_ids'][:doc['prompt_tokens']].tolist()
        probes.append((language, kind, case, contenders, alternatives))
    scores = teacher(model, tokenizer, list(jobs.values()), check)
    codec = ByteLevelCodec(tokenizer.path)
    free = gpu_generations(model, tokenizer, codec, list(docs.items()), check)
    bins, records = defaultdict(Counter), []
    for language, kind, case, contenders, variants in probes:
        scored = [{'value': value, 'role': role, **scores[case.prompt, value]} for value, role in contenders.items()]
        rank = rankings(case, scored)
        metric = 'first_token_logp' if kind == 'one-bpe' else 'sequence_sum_logp'
        outputs = {}
        for label, current in {'full': case, **variants}.items():
            generated = free[current.prompt]
            correct = legacy_score(current, generated['text'])['full_answer_correct']
            outputs[label] = {'case': asdict(current), **generated, 'correct': correct}
        for name in (f'{language}/{kind}', 'all'):
            found = bins[name]
            found['count'] += 1
            found['candidate_correct_strict'] += rank[metric]['correct_strict_winner']
            found['free_correct'] += outputs['full']['correct']
            found['first_token_error'] += free[case.prompt]['token_ids'][:1] != tokenizer.encode_user_text(case.answer)[:1]
            for label in variants:
                found[f'{label}_count'] += 1
                found[f'{label}_correct'] += outputs[label]['correct']
        records.append({'case_id': case.case_id, 'language': language, 'stratum': kind,
                        'context_candidate_ranking': rank, 'candidates': scored, 'outputs': outputs})
    return {'scope': 'Diagnostic only. Fixed sample without development gate input.', 'groups': count,
            'summary': dict(bins), 'records': records}


def verify_original_free(model, tokenizer, codec, rows, check):
    verified = 0
    for start in (0, len(rows) // 2 // GEOMETRY[0] * GEOMETRY[0]):
        batch = rows[start:start + GEOMETRY[0]]
        generated = gpu_generations(model, tokenizer, codec, [(row['prompt'], row['prompt_ids']) for row in batch], check)
        if any(generated[row['prompt']]['token_ids'] != row['token_ids'] for row in batch):
            raise ValueError('Original free generation did not reproduce the archived token sequence')
        verified += len(batch)
    return verified


def run(output):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _runtime
    from training.m698_protocol import checked_cache
    from training.m698_training import load_locked
    from training.resources import ResourceMonitor

    output = fresh(output)
    config, freeze, chosen, final, panel = artifact_paths()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    corpora = read(checked_ref(freeze['grounding_corpora']))
    pool = {lang: sorted({value for seed in SEEDS for value in corpora['D1'][str(seed)]['inputs'][lang]}) for lang in ('ru', 'en')}
    output.mkdir(mode=0o700)
    runtime, cache = _runtime(), checked_cache(config)
    _configure_cuda(69901)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = monotonic()
    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        def check():
            state = monitor.snapshot()
            if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > 900:
                raise RuntimeError('Endpoint diagnostic exceeded its CUDA telemetry, VRAM or wall envelope')
        results = {}
        for seed in SEEDS:
            archive, endpoints = paired_rows(chosen, final, panel, seed)
            selected, controls = selection(archive, panel['metadata'], seed)
            for arm in ('D0', 'D1'):
                other = 'D1' if arm == 'D0' else 'D0'
                pin = endpoints[arm]
                model, _ = load_locked(checked_ref(pin['checkpoint']))
                model.eval()
                reproduced = verify_original_free(model, tokenizer, codec, archive[arm], check)
                observations = measure(model, tokenizer, codec, (archive[arm], archive[other]), selected, controls,
                                       check, corpora[arm][str(seed)], pool)
                del model
                torch.cuda.empty_cache()
                data = {'checkpoint': pin['checkpoint'], 'source_readout': pin['readout'],
                        'source_raw_free_generation': pin['raw_development'], 'records': observations}
                path = output/f'{arm}-{seed}.json'
                write_new(path, data)
                results[f'{arm}-{seed}'] = {'artifact': ref(path), 'matched_cases': len(selected),
                                               'counterfactual_cases': len(controls), 'token_exact_free_reproductions': reproduced,
                                               'metrics': summary(observations)}
                print(f'{arm}-{seed} completed {len(selected)} candidate traces and {len(controls)} counterfactual sets', flush=True)
    finally:
        resources = monitor.stop()
    if checked_cache(config) != cache:
        raise ValueError('Fixed Triton cache changed while evaluating the diagnostic')
    write_new(output/'result.json', {'status': 'PASS', 'kind': 'alice.m699.readout-diagnosis.v1',
        'code': ref(Path(__file__)), 'open_development': freeze['suites']['dev'], 'selection': ref(ARCHIVE/'selection-v1.json'),
        'history_closed_held_inference': True, 'cohort_selection': 'All RU-1-BPE pair discordances, individual RU-1-BPE '
            'changes, individual EN novel-simple and hard-key changes, and absent-key changes or neighbor answers. '
            'Counterfactuals are stratified deterministic samples and include correct controls.',
        'ranking': 'Length-one expected value: first token including a refusal-onset alternative. Multitoken: joint '
            'value-plus-EOS logp, plus per-token normalized, value-only length-normalized and first-token sensitivities. '
            'Score equalities are ties. The external candidate is an observed unsupported alternative, never eligible for B.',
        'intervention_scope': 'C and other variants are diagnostic prompt interventions, excluded from independent dev gates.',
        'by_endpoint': results, 'runtime': runtime, 'cache': cache, 'resources': resources, 'wall_s': monotonic()-started})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args().output)
