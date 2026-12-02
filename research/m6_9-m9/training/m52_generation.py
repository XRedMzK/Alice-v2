"""Fixed M5.2 decoding protocol and token/byte metrics, without answer targets."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

MODES = [
    {'mode': 'greedy', 'temperature': 0.0, 'top_p': 1.0, 'seeds': [5150]},
    {'mode': 'temperature', 'temperature': 0.8, 'top_p': 1.0, 'seeds': [5250, 5251, 5252]},
    {'mode': 'top_p', 'temperature': 0.8, 'top_p': 0.9, 'seeds': [5250, 5251, 5252]},
]
MAX_NEW_TOKENS = 64
FORBIDDEN_PROTOCOL_IDS = (0, 1, 3, 4, 5)


def bytelevel_inverse():
    """The standard reversible GPT-2/Tokenizers ByteLevel byte alphabet."""
    initial = list(range(ord('!'), ord('~') + 1)) + list(range(161, 173)) + list(range(174, 256))
    values = list(initial); characters = list(initial); extra = 0
    for byte in range(256):
        if byte not in initial:
            values.append(byte); characters.append(256 + extra); extra += 1
    return {chr(codepoint): byte for byte, codepoint in zip(values, characters)}


class ByteLevelCodec:
    def __init__(self, tokenizer_json):
        self.path = Path(tokenizer_json); raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest(); document = json.loads(raw)
        if document.get('normalizer') is not None or document['model']['type'] != 'BPE':
            raise ValueError('Literal unnormalized ByteLevel BPE required')
        inverse = bytelevel_inverse(); vocab = document['model']['vocab']
        self.vocabulary = len(vocab)
        if sorted(vocab.values()) != list(range(self.vocabulary)):
            raise ValueError('Dense tokenizer IDs required')
        self.pieces = {}
        for text, index in vocab.items():
            if index >= 7:
                self.pieces[index] = bytes(inverse[character] for character in text)

    def literal_bytes(self, ids):
        ids = list(ids)
        if any(type(index) is not int or not 0 <= index < self.vocabulary for index in ids):
            raise ValueError('Generated ID outside tokenizer vocabulary')
        return b''.join(self.pieces[index] for index in ids if index >= 7)


def utf8_diagnostics(raw):
    """Strictly parse bytes, including genuine U+FFFD and invalid suffixes."""
    errors = []; position = 0
    while position < len(raw):
        try:
            raw[position:].decode('utf-8', errors='strict')
            break
        except UnicodeDecodeError as error:
            start, end = position + error.start, position + error.end
            truncated = error.reason == 'unexpected end of data' and end == len(raw)
            errors.append({'start': start, 'end': end, 'reason': error.reason, 'truncated_suffix': truncated})
            position = max(end, start + 1)
    return {'utf8_valid': not errors, 'utf8_errors': errors,
            'utf8_truncated_suffix': any(row['truncated_suffix'] for row in errors),
            'utf8_malformed_sequence': any(not row['truncated_suffix'] for row in errors),
            'utf8_error_bytes': sum(row['end'] - row['start'] for row in errors)}


def generation_metrics(token_ids, codec, *, stop_reason, max_new_tokens=MAX_NEW_TOKENS):
    token_ids = list(token_ids)
    if len(token_ids) > max_new_tokens:
        raise ValueError('Actual generation exceeded its declared token cap')
    raw = codec.literal_bytes(token_ids); text = raw.decode('utf-8', errors='replace')
    literal = [index for index in token_ids if index >= 7]
    pairs = list(zip(literal, literal[1:])); n, n_pairs = len(literal), len(pairs)
    controls = Counter(character for character in text if unicodedata.category(character) == 'Cc' and character not in '\t\n\r')
    utf8 = utf8_diagnostics(raw)
    return {'literal_tokens': n, 'literal_bigram_positions': n_pairs,
        'distinct_literal_tokens': len(set(literal)), 'distinct_literal_bigrams': len(set(pairs)),
        'distinct_1': len(set(literal)) / n if n else None,
        'distinct_2': len(set(pairs)) / n_pairs if n_pairs else None,
        'repeated_bigram_fraction': 1 - len(set(pairs)) / n_pairs if n_pairs else None,
        'eos_emitted': 2 in token_ids, 'early_eos': 2 in token_ids and len(token_ids) < max_new_tokens,
        'stop_emitted': 6 in token_ids, 'early_stop': 6 in token_ids and len(token_ids) < max_new_tokens,
        'forbidden_protocol_ids': sum(index in FORBIDDEN_PROTOCOL_IDS for index in token_ids),
        'protocol_zero_scope': 'IDs0/1/3/4/5 excluded by sampler mask; zero is not learned protocol compliance',
        'raw_literal_bytes': len(raw), 'raw_literal_bytes_hex': raw.hex(),
        'decoded_characters': len(text), 'unwanted_Cc_characters': sum(controls.values()),
        'unwanted_Cc_fraction': sum(controls.values()) / len(text) if text else None,
        'unwanted_Cc_codepoints': {f'U+{ord(character):04X}': count for character, count in sorted(controls.items())},
        'Cc_scope': 'Unicode category Cc in replacement-decoded literal bytes, excluding TAB/LF/CR',
        'utf8_truncated_suffix_at_length_cap': utf8['utf8_truncated_suffix'] and stop_reason == 'max_new_tokens',
        **utf8}


def load_protocol(path):
    raw = Path(path).read_bytes(); document = json.loads(raw)
    if (document.get('stage') != 'M5.2' or document.get('frozen_before_GPU_runs') is not True
            or document.get('modes') != MODES or document.get('max_new_tokens') != MAX_NEW_TOKENS
            or document.get('repetition_penalty') is not False):
        raise ValueError('Generation protocol differs from frozen M5.2 settings')
    prefixes = document['prefixes']
    if len(prefixes) != 8 or len({row['id'] for row in prefixes}) != 8:
        raise ValueError('M5.2 requires eight distinct frozen prompts')
    for row in prefixes:
        if not isinstance(row['text'], str) or not row['text'] or row['domain'] not in ('ru', 'en', 'code', 'cpp'):
            raise ValueError('Malformed fixed prompt')
        row['text'].encode('utf-8', errors='strict')
    return document, hashlib.sha256(raw).hexdigest()


def sampling_cases(protocol):
    for prefix in protocol['prefixes']:
        for setting in protocol['modes']:
            for seed in setting['seeds']:
                yield {**prefix, 'mode': setting['mode'], 'temperature': setting['temperature'],
                       'top_p': setting['top_p'], 'seed': seed}


def aggregate_cases(records):
    """Case-macro statistics; never create bigrams across independent samples."""
    def summarize(rows):
        def mean(name):
            values = [row['metrics'][name] for row in rows if row['metrics'][name] is not None]
            return sum(values) / len(values) if values else None
        return {'cases': len(rows), 'completed_cases': sum(row['case_complete'] for row in rows),
            'nonempty_literal_cases': sum(row['metrics']['literal_tokens'] > 0 for row in rows),
            **{f'mean_{name}': mean(name) for name in ('distinct_1', 'distinct_2', 'repeated_bigram_fraction', 'unwanted_Cc_fraction')},
            **{f'{name}_rate': mean(name) for name in ('early_eos', 'eos_emitted', 'early_stop', 'utf8_valid',
                'utf8_truncated_suffix', 'utf8_malformed_sequence')},
            'forbidden_protocol_ids': sum(row['metrics']['forbidden_protocol_ids'] for row in rows),
            'scope': 'Macro over recorded cases; null metrics omitted only when undefined for empty/one-token text; partial cases retained and counted explicitly'}
    return {'all': summarize(records),
            'by_mode': {mode['mode']: summarize([row for row in records if row['mode'] == mode['mode']]) for mode in MODES},
            'by_mode_domain': {mode['mode']: {domain: summarize([row for row in records if row['mode'] == mode['mode'] and row['domain'] == domain])
                for domain in ('ru', 'en', 'code', 'cpp')} for mode in MODES}}


def load_model_checkpoint(path, tokenizer_sha256, *, anchor=False, expected_vocab_size=32768):
    """Strict owned local snapshot loading on CPU/meta; no production activation."""
    import os
    import torch
    from training.checkpoint import load_checkpoint
    from training.m51_engine import tensor_hash
    from training.m52_models import ROOT, build_model, model_manifest
    from training.m51_transformer import SimpleTransformer, TransformerConfig
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid():
        raise ValueError('Owned regular local checkpoint required')
    with path.open('rb') as handle:
        source_sha = hashlib.file_digest(handle, 'sha256').hexdigest()
    state = load_checkpoint(path); config = state['config']
    if config['tokenizer_sha256'] != tokenizer_sha256:
        raise ValueError('Generation checkpoint uses a different tokenizer')
    for source, digest in config['source_sha256'].items():
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen checkpoint source changed: ' + source)
    if anchor:
        if config.get('family') != 'transformer' or config.get('stage') != 'main' or config.get('seed') != 5150 or state['counts']['targets'] != 30_000_000:
            raise ValueError('Anchor must be the existing M5.1 Transformer30M checkpoint')
        with torch.device('meta'):
            model = SimpleTransformer(TransformerConfig(**config['model_config']))
        variant = 'M5.1 Transformer'; architecture = model.config.architecture_hash()
    else:
        if state.get('checkpoint_kind') != 'm52.model_only.v1' or config.get('model_seed') not in (5150, 5251) or config.get('data_seed') != 5150:
            raise ValueError('Explicit M5.2 model-only snapshot and declared seeds required')
        if state['source_sha256'] != config['source_sha256']:
            raise ValueError('Snapshot source identity differs from configuration')
        variant = config['variant']
        with torch.device('meta'):
            model = build_model(variant, config['model_config'])
        manifest = model_manifest(model, variant); saved = state['model_manifest']
        if (manifest['architecture_sha256'] != saved['architecture_sha256'] or manifest['tensors'] != saved['tensors']
                or manifest['parameters']['total'] != saved['parameters']['total']):
            raise ValueError('M5.2 architecture/tensor manifest differs')
        architecture = manifest['architecture_sha256']
    if model.config.vocab_size != expected_vocab_size:
        raise ValueError('Generation model vocabulary differs')
    if not torch.equal(state['model']['embed_tokens.weight'], state['model']['lm_head.weight']):
        raise ValueError('Checkpoint tied aliases differ')
    model.load_state_dict(state['model'], strict=True, assign=True)
    model.lm_head.weight = model.embed_tokens.weight
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError('Nonfinite generation weights')
    before = tensor_hash(model)
    if not anchor and before != state['model_tensor_sha256']:
        raise ValueError('Snapshot tensor digest differs')
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != source_sha:
            raise ValueError('Checkpoint changed during load')
    metadata = {'variant': variant, 'anchor': anchor, 'checkpoint': str(path.resolve()), 'checkpoint_sha256': source_sha,
        'architecture_sha256': architecture, 'step': state['step'], 'counts': state['counts'],
        'model_seed': config.get('model_seed', config.get('seed')), 'data_seed': config['data_seed'],
        'model_tensor_sha256_before': before, 'parameters': model.parameter_counts(),
        'endpoint': state.get('endpoint'), 'initial_model_sha256': state['initial_model_sha256'],
        'checkpoint_source_sha256': config['source_sha256'], 'tokenizer_sha256': tokenizer_sha256,
        'activation': False, 'Bridge': False, 'Memory': False}
    return model.eval(), metadata
