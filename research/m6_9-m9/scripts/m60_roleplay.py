"""Text-only GPT4 roleplay qualification, quarantined until independent review.

One pinned first dialogue per character, bilingual collection TRAIN-only. No
image/PIL decoding, GPT3.5 fallback, new inference, SFT export or corpus writer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
REVISION = 'c90229b1916159a24d88428972b2771022d4b52a'
PLAN = ROOT / 'docs/evidence/m6_0/roleplay_source_plan.json'
QUARANTINE = ROOT / 'data/m6_0/roleplay-quarantine-v1'
GPT4 = {'gpt-4', 'gpt-4-0314', 'gpt-4-0613'}
QUERY = 'SELECT name,context,char_id,dialogues[1] AS first_dialogue,array_length(dialogues) AS dialogue_count FROM read_parquet(?) ORDER BY char_id'
COLLECTION = 'roleplay:ilyagusev/gpt_roleplay_realm:' + REVISION
FICTION = re.compile(r'(?i)\b(?:elf|elves|fairy|faerie|dragon|wizard|sorcerer|witch|dwarf|gnome|alien|mythical|magical|fantasy|sylph|mermaid|centaur|unicorn|cyborg|android|vampire|werewolf|ghost|demon|angel|nymph|goblin|pixie|sprite|talking (?:cat|dog|animal))\b|эльф|дракон|волшеб|чароде|колдун|ведьм|гном|фея|феи|инопланет|сильф|русал|кентавр|киборг|единорог|магическ|робот|летающ|небесн|мифическ|сказочн|вампир|оборотен|призрак|демон|ангел|нимф|гоблин|леший|домовой|баба.?яга|кощей')
HIGH_STAKES = re.compile(r'(?i)\b(?:medical|medicine|doctor|diagnos\w*|treatment|symptoms?|diseases?|vaccin\w*|dosage|prescriptions?|investments?|stocks?|loans?|banking|financial|finance|tax(?:es)?|bitcoin|cryptocurrency|mortgage|suicid\w*|depression|therapy)\b|медицин|врач|лечени|болезн|здоров|диагноз|лекарств|дозиров|инвест|кредит|ипотек|страхов|налог|валют|бирж|финанс|депресси|самоубий|суицид|психотерап')
PRACTICAL = re.compile(r'(?i)\b(?:recipe|recipes|instructions?|tutorial|physics|chemistry|quantum|scientific|programming|politic\w*|president|government|surgery)\b|рецепт|инструкци|почин|ремонт|физик|хими[яию]|квантов|научн|программир|политик|президент|операци[яию]|правительств')
EXTERNAL = re.compile(r'(?i)harry potter|hogwarts|voldemort|gandalf|frodo|tolkien|middle.?earth|starfleet|star trek|marvel|dc comics|gotham|arkham|batman|superman|spider.?man|star wars|darth|tatooine|lightsaber|\bjedi\b|pokemon|pikachu|naruto|warcraft|disney|agatha christie|einstein|elon musk|sherlock holmes|гарри поттер|хогвартс|волан.дe.морт|гэндальф|фродо|толкиен|бэтмен|супермен|зв[её]здные войны|дарт |покемон|пикачу|наруто|агата кристи|эйнштейн|илон маск|шерлок холмс|from (?:the )?(?:franchise|series|anime|game|novel)|из (?:вселенной|франшизы|аниме|сериала|игры|романа)')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def ref(path):
    path = Path(path)
    return {'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'bytes': path.stat().st_size}


def candidate(row, source):
    """A structural/rights-topic filter. Root quality/PII/BPE remains mandatory."""
    if set(row) != {'name', 'context', 'char_id', 'first_dialogue', 'dialogue_count'}:
        return None, None, 'roleplay_unexpected_or_image_columns'
    domain = source['domain']
    first, name, context, char_id = (row.get('first_dialogue'), row.get('name'), row.get('context'), row.get('char_id'))
    if (domain not in ('ru', 'en') or not all(isinstance(x, str) and x.strip() for x in (name, context, char_id))
            or re.fullmatch(r'[\w.-]{1,180}', char_id) is None or len(name) > 200
            or len(context.encode()) > 65536 or row.get('dialogue_count') != 20 or not isinstance(first, dict)):
        return None, None, 'roleplay_invalid_character_schema'
    if not isinstance(first.get('model_name'), str) or first['model_name'] not in GPT4:
        return None, None, 'roleplay_first_dialogue_not_GPT4'
    topic, chat = first.get('topic'), first.get('chat')
    if not isinstance(topic, str) or not topic.strip() or len(topic) > 2000 or not isinstance(chat, list) or not 2 <= len(chat) <= 64:
        return None, None, 'roleplay_invalid_first_dialogue'
    if EXTERNAL.search(name + '\n' + context + '\n' + topic):
        return None, None, 'roleplay_external_persona_or_underlying_rights_unqualified'
    if FICTION.search(context) is None:
        return None, None, 'roleplay_not_clearly_fictional_original_or_folklore'
    if HIGH_STAKES.search(context + '\n' + topic):
        return None, None, 'roleplay_high_stakes_topic_or_context'
    if PRACTICAL.search(topic):
        return None, None, 'roleplay_unverified_practical_factual_topic'
    parts = []
    if domain == 'ru':
        parts.extend(['Вымышленный персонаж: ' + name.strip(), 'Описание персонажа:\n' + context.strip(), 'Тема вымышленного диалога: ' + topic.strip()])
    else:
        parts.extend(['Fictional character: ' + name.strip(), 'Character description:\n' + context.strip(), 'Fictional dialogue topic: ' + topic.strip()])
    if len(chat) % 2:
        return None, None, 'roleplay_incomplete_ending'
    for index, message in enumerate(chat):
        role = 'user' if index % 2 == 0 else 'char'
        if (not isinstance(message, dict) or message.get('role') != role or not isinstance(message.get('content'), str)
                or not message['content'].strip() or len(message['content'].encode()) > 32768):
            return None, None, 'roleplay_message_role_or_bound'
        content = message['content'].strip()
        if HIGH_STAKES.search(content) or PRACTICAL.search(content):
            return None, None, 'roleplay_unverified_factual_or_high_stakes_claim_topic'
        label = ('Пользователь' if role == 'user' else name.strip()) if domain == 'ru' else ('User' if role == 'user' else name.strip())
        parts.append(label + ': ' + content)
    text = '\n\n'.join(parts) + '\n'
    if len(text.encode()) > 1 << 20:
        return None, None, 'roleplay_document_bound'
    identifier = hashlib.sha256(char_id.encode()).hexdigest()
    selected_sha = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    record = {'id': 'm60:roleplay:' + domain + ':' + identifier[:24], 'domain': domain,
              'group_id': COLLECTION, 'source_task_id': 'roleplay-first-dialogue:' + domain + ':' + identifier,
              'plot_id': COLLECTION, 'repository': 'IlyaGusev/gpt_roleplay_realm',
              'source_id': source['key'], 'title': name, 'revision': REVISION,
              'source_url': 'https://huggingface.co/datasets/IlyaGusev/gpt_roleplay_realm/blob/' + REVISION + '/' + source['upstream_path'],
              'source_container_sha256': source['expected_sha256'], 'source_fields_sha256': selected_sha,
              'raw_character_id': char_id, 'first_dialogue_index': 0, 'actual_dialogue_model_name': first['model_name'],
              'description_model_provenance': 'GPT4 according to pinned publisher README; no invented generation seed or unpublished logs.',
              'rights_category': 'synthetic_verified', 'provenance_class': 'synthetic_verified',
              'license': 'CC-BY-4.0', 'rights_evidence': source['rights_evidence'],
              'genre': 'fictional_character_narrative_dialogue', 'requested_split': 'train',
              'role_split_verified': True, 'clm_only': True,
              'omitted_dialogues': 19, 'image_columns_selected': False,
              'attribution': 'IlyaGusev and GPT Role-play Realm dataset contributors, CC-BY4.0; pinned source URL/revision retained.',
              'changes': 'Selected original description and only first actual GPT4 dialogue; omitted greeting/example/other19 chats/images; added CLM labels; original content otherwise retained.',
              'future_sft_evaluation_exclusion_group': COLLECTION}
    return record, text, None


def _decoder():
    target = Path('/tmp/alice-m60-parquet')
    if not target.is_dir():
        raise RuntimeError('Existing isolated DuckDB decoder required; no automatic install')
    sys.path.insert(0, str(target))
    import duckdb
    if duckdb.__version__ != '1.4.2' or not Path(duckdb.__file__).resolve().is_relative_to(target):
        raise ValueError('Pinned isolated DuckDB decoder version differs')
    db = duckdb.connect()
    for statement in ("SET threads=1", "SET memory_limit='512MB'", 'SET autoinstall_known_extensions=false', 'SET autoload_known_extensions=false'):
        db.execute(statement)
    return db


def prepare():
    from training.m60_acquisition import Acquisition
    from alice.native.tokenizer import NativeTokenizer
    from training.m50_corpus import TOKENIZER, TOKENIZER_SHA256
    plan_raw = PLAN.read_bytes()
    plan = json.loads(plan_raw)
    if QUARANTINE.exists():
        raise FileExistsError('Use a new immutable roleplay quarantine version')
    started = time.time()
    acquisition = Acquisition()
    QUARANTINE.mkdir()
    QUARANTINE.chmod(0o700)
    e = ROOT / 'docs/evidence/m6_0'
    policy = {'kind': 'alice.m60.roleplay-fixed-filter-policy.v1', 'created_unix': time.time(),
              'first_dialogue_GPT4_only': sorted(GPT4), 'fiction_regex': FICTION.pattern,
              'external_persona_regex': EXTERNAL.pattern, 'high_stakes_regex': HIGH_STAKES.pattern,
              'practical_factual_regex': PRACTICAL.pattern, 'manual_sample_size': 16, 'samples_per_language': 8,
              'independent_pass_required': '16/16; any critical coherence/continuity/completeness/privacy/provenance failure excludes entire branch; no threshold tuning or resampling after exposure.',
              'whole_bilingual_collection_train_only': True, 'image_columns_selected': False,
              'query': QUERY, 'producer_sha256': sha(Path(__file__))}
    policy_path = e / 'roleplay_filter_policy.json'
    write_new(policy_path, policy)
    producer = ROOT / 'scripts/prepare_m60_corpus.py'
    raw = producer.read_bytes()
    with (QUARANTINE / 'core_quality_executed.py.txt').open('xb') as handle:
        handle.write(raw)
    namespace = {'__file__': str(producer), '__name__': 'roleplay_core_quality_frozen'}
    exec(compile(raw, str(producer), 'exec'), namespace)
    tokenizer = NativeTokenizer(TOKENIZER)
    if tokenizer.artifact_hash != TOKENIZER_SHA256:
        raise ValueError('Production BPE differs')
    files, sample = [], []
    db = _decoder()
    try:
        for source in plan['sources']:
            acquisition.guard()
            rights_path = (ROOT / source['rights_evidence']['path']).resolve()
            if not rights_path.is_relative_to(ROOT) or sha(rights_path) != source['rights_evidence']['sha256']:
                raise ValueError('Pinned roleplay rights evidence changed')
            rights = json.loads(rights_path.read_text())
            if not rights.get('qualified_rights') or rights.get('revision') != REVISION or rights.get('license') != 'CC-BY-4.0':
                raise ValueError('Explicit publisher CC-BY4 qualification required')
            path = acquisition.fetch(source['url'], source['key'], expected_bytes=source['expected_bytes'],
                                     expected_sha256=source['expected_sha256'], max_bytes=source['max_bytes'])
            source = {**source, 'local_path': str(path.relative_to(ROOT))}
            cursor = db.execute(QUERY, [str(path)])
            columns = [x[0] for x in cursor.description]
            if columns != ['name', 'context', 'char_id', 'first_dialogue', 'dialogue_count']:
                raise ValueError('Unexpected roleplay text-only projection')
            counts, models, records = Counter(), Counter(), []
            out = QUARANTINE / (source['domain'] + '.jsonl')
            with out.open('x') as stream:
                while batch := cursor.fetchmany(1):
                    acquisition.guard()
                    row = dict(zip(columns, batch[0]))
                    counts['characters_seen'] += 1
                    first = row.get('first_dialogue')
                    models[str(first.get('model_name')) if isinstance(first, dict) else 'MISSING'] += 1
                    record, text, reason = candidate(row, source)
                    if not reason:
                        reason = namespace['quality_reason'](text, source['domain'])
                    if reason:
                        counts['rejected:' + reason] += 1
                        continue
                    ids = tokenizer.encode_user_text(text)
                    if not 128 <= len(ids) <= 262144 or tokenizer.decode(ids) != text:
                        counts['rejected:BPE_length_or_roundtrip'] += 1
                        continue
                    targets = len(ids) + 1
                    if counts['potential_targets'] + targets > source['max_train_targets']:
                        counts['rejected:finite_source_target_cap'] += 1
                        continue
                    item = {'record': record, 'text': text, 'body_sha256': hashlib.sha256(text.encode()).hexdigest(), 'potential_targets': targets}
                    stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n')
                    counts['potential_documents'] += 1
                    counts['potential_targets'] += targets
                    # Fixed candidate source has <1K rows; retain only16 sample
                    # candidates globally, never images or the whole corpus.
                    rank = hashlib.sha256(('roleplay-review-6060:' + record['id']).encode()).hexdigest()
                    records.append((rank, item))
                    records.sort(key=lambda x: x[0])
                    if len(records) > 8:
                        records.pop()
            if counts['characters_seen'] != source['expected_characters']:
                raise ValueError('Pinned roleplay character count differs')
            records.sort(key=lambda x: x[0])
            if len(records) < 8:
                raise ValueError('Too few qualified candidates for fixed independent8-per-language review')
            sample.extend(item for _, item in records[:8])
            files.append({'domain': source['domain'], 'source': source,
                          'text_candidates': ref(out), 'counts': dict(counts), 'actual_first_dialogue_models': dict(models)})
            print(json.dumps({'domain': source['domain'], 'counts': dict(counts), 'models': dict(models)}), flush=True)
    finally:
        db.close()
        acquisition.close()
    if PLAN.read_bytes() != plan_raw:
        raise ValueError('Frozen roleplay plan changed')
    sample_path = e / 'roleplay_review_sample.jsonl'
    with sample_path.open('x') as handle:
        for row in sample:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'kind': 'alice.m60.roleplay-quarantine.v1', 'status': 'PENDING_INDEPENDENT_REVIEW',
                'source_plan_sha256': hashlib.sha256(plan_raw).hexdigest(), 'files': files,
                'review_sample': ref(sample_path), 'filter_policy': ref(policy_path),
                'query': QUERY, 'image_columns_selected': False, 'images_decoded': 0,
                'tokenizer_sha256': TOKENIZER_SHA256, 'core_quality_source_sha256': hashlib.sha256(raw).hexdigest(),
                'selection_producer_sha256': sha(Path(__file__)), 'admitted_corpus_targets': 0,
                'future_SFT_is_separate': True, 'collection_train_only': COLLECTION,
                'completed_unix': time.time(), 'wall_s': time.time() - started}
    write_new(QUARANTINE / 'manifest.json', manifest)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    write_new(e / 'roleplay_preparation_receipt.json', {'passed': True, 'status': manifest['status'],
              'quarantine_manifest': ref(QUARANTINE / 'manifest.json'), 'files': files,
              'review_sample': ref(sample_path), 'filter_policy': ref(policy_path),
              'cpu_core_seconds': usage.ru_utime + usage.ru_stime, 'peak_rss_bytes': usage.ru_maxrss * 1024,
              'wall_s': manifest['wall_s'], 'images_decoded': 0, 'corpus_targets_added': 0})


def roleplay_records(path, source, guard, stats):
    """Replay ONLY sealed reviewed text, bound to the actual raw Parquet SHA."""
    if (source.get('revision') != REVISION or source.get('license') != 'CC-BY-4.0'
            or source.get('requested_split') != 'train' or source.get('role_split_verified') is not True
            or source.get('rights_category') != 'synthetic_verified' or sha(path) != source['expected_sha256']):
        raise ValueError('Unqualified roleplay source identity/split')
    manifest_path = ROOT / source['quarantine_manifest']['path']
    review_path = ROOT / source['synthetic_verification']['path']
    if sha(manifest_path) != source['quarantine_manifest']['sha256'] or sha(review_path) != source['synthetic_verification']['sha256']:
        raise ValueError('Roleplay review/quarantine binding changed')
    manifest, review = json.loads(manifest_path.read_text()), json.loads(review_path.read_text())
    if (not review.get('passed') or review.get('critical_failures') != 0 or review.get('reviewed_samples') != 16
            or review.get('quarantine_manifest_sha256') != source['quarantine_manifest']['sha256']
            or review.get('review_sample_sha256') != manifest['review_sample']['sha256']):
        raise PermissionError('Independent fixed16/16 roleplay review required; no fallback')
    entry = next(x for x in manifest['files'] if x['domain'] == source['domain'])
    prepared = ROOT / entry['text_candidates']['path']
    if sha(prepared) != entry['text_candidates']['sha256']:
        raise ValueError('Reviewed roleplay text candidates changed')
    with prepared.open() as handle:
        for line in handle:
            guard()
            row = json.loads(line)
            record, text = row['record'], row['text']
            if (hashlib.sha256(text.encode()).hexdigest() != row['body_sha256']
                    or record['actual_dialogue_model_name'] not in GPT4 or record['group_id'] != COLLECTION
                    or record['requested_split'] != 'train' or record['source_container_sha256'] != source['expected_sha256']):
                raise ValueError('Reviewed roleplay row identity/provenance changed')
            stats['roleplay_reviewed_characters'] += 1
            yield {**record, 'synthetic_verification': source['synthetic_verification'],
                   'role_split_verified': True, 'rights_evidence': source['rights_evidence']}, text, None


def qualify():
    review_path = ROOT / 'docs/evidence/m6_0/roleplay_review.json'
    manifest_path = QUARANTINE / 'manifest.json'
    manifest, review = json.loads(manifest_path.read_text()), json.loads(review_path.read_text())
    if (not review.get('passed') or review.get('critical_failures') != 0 or review.get('reviewed_samples') != 16
            or review.get('quarantine_manifest_sha256') != sha(manifest_path)
            or review.get('review_sample_sha256') != manifest['review_sample']['sha256']):
        raise PermissionError('No admission without independent fixed16/16 review; no resampling')
    sources = []
    for entry in manifest['files']:
        source = {**entry['source'], 'rights_category': 'synthetic_verified', 'role_split_verified': True,
                  'quarantine_manifest': {k: v for k, v in ref(manifest_path).items() if k != 'bytes'},
                  'synthetic_verification': {k: v for k, v in ref(review_path).items() if k != 'bytes'}}
        sources.append(source)
    write_new(ROOT / 'docs/evidence/m6_0/roleplay_qualified_sources.json',
              {'passed': True, 'sources': sources, 'admitted_corpus_targets': 0, 'whole_collection_train_only': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'qualify'))
    args = parser.parse_args()
    prepare() if args.command == 'prepare' else qualify()
