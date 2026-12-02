"""Fixed M57 literal free-generation protocol and trusted full-state readouts."""
from __future__ import annotations
import ast
import hashlib
import json
import os
from pathlib import Path
import stat

from training.m52_generation import (ByteLevelCodec, generation_metrics, sampling_cases,
                                     FORBIDDEN_PROTOCOL_IDS)
from training.m53_generation import structural_metrics as _structural_metrics
TOKENIZER_SHA256 = 'e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'

ROOT = Path(__file__).resolve().parents[1]
MAX_NEW_TOKENS = 128
MODES = [
    {'mode': 'greedy', 'temperature': 0.0, 'top_p': 1.0, 'seeds': [5157]},
    {'mode': 'top_p', 'temperature': 0.8, 'top_p': 0.9, 'seeds': [5257]},
]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


PROMPTS_SHA256 = '70df81012aa196d07730b44d00d0180b5c7adad9d1d8a22eb67597cdf114b1a8'
SOURCE_CHECKPOINT_SHA256 = 'b8ffcb397e00f412e215ce1bae055f0cf25466713e98e87ba7c148a4c91e915b'


def load_protocol(path):
    value = json.loads(Path(path).read_text())
    prefixes = value.get('prefixes', [])
    if (sha(path) != PROMPTS_SHA256 or value.get('kind') != 'alice.m57.fixed-generation.v1'
            or value.get('stage') != 'M5.7' or value.get('frozen_before_training') is not True
            or value.get('modes') != MODES or value.get('prompt_revision') != 1
            or value.get('max_new_tokens') != MAX_NEW_TOKENS
            or value.get('repetition_penalty') is not False or value.get('format_repair') is not False
            or len(prefixes) != 12 or len({r['id'] for r in prefixes}) != 12
            or sorted(r['domain'] for r in prefixes) != ['en']*6+['ru']*6):
        raise ValueError('M57 requires its frozen independent twelve-prompt/two-mode/128-token protocol')
    for row in prefixes:
        if not isinstance(row.get('text'), str) or not row['text']:
            raise ValueError('A literal nonempty prefix is required')
        row['text'].encode('utf-8', errors='strict')
    return value, sha(path)


def load_model_checkpoint(path, tokenizer_sha256=TOKENIZER_SHA256, *, expected_parameters=137942672):
    """Load only model tensors to the GPU later; optimizer remains mmap CPU data."""
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model, model_manifest
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Symlink checkpoints are not accepted')
    path = path.resolve()
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError('Owned local regular checkpoint required')
    digest = sha(path)
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    kind = state.get('checkpoint_kind')
    if kind not in ('m56.resume_full.v1', 'm57.resume_full.v1'):
        raise ValueError('M57 readouts require full source balanced440M or M57 checkpoint')
    if any(key not in state for key in ('optimizer', 'scheduler', 'rng', 'data_state')):
        raise ValueError('Full checkpoint metadata is incomplete; this loader is not a Resume validator')
    c = state['config']
    if (c['variant'] != 'A' or c['tokenizer_sha256'] != tokenizer_sha256
            or sha(c['tokenizer_path']) != tokenizer_sha256
            or kind == 'm56.resume_full.v1' and (state['counts']['targets'] != 440000000 or c.get('data_order') != 'balanced' or digest != SOURCE_CHECKPOINT_SHA256)):
        raise ValueError('Native A/tokenizer/full source identity differs')
    if kind=='m57.resume_full.v1' and (not 440000000<=state['counts']['targets']<=460000000 or c.get('data_order') not in ('ordinary','mixed')):
        raise ValueError('M57 checkpoint target scope differs')
    for name, expected in state['source_sha256'].items():
        if sha(ROOT/name) != expected:
            raise ValueError('Pinned numerical source differs: '+name)
    if c['source_sha256'] != state['source_sha256']:
        raise ValueError('Checkpoint/config numerical source maps differ')
    weights = state['model']
    if not torch.equal(weights['embed_tokens.weight'], weights['lm_head.weight']):
        raise ValueError('Tied aliases differ')
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all()
           for value in weights.values() if torch.is_floating_point(value)):
        raise ValueError('Expected finite FP32 native model weights')
    with torch.device('meta'):
        model = build_model('A', c['model_config'])
    model.load_state_dict(weights, strict=True, assign=True)
    model.lm_head.weight = model.embed_tokens.weight
    manifest = model_manifest(model, 'A')
    saved = state['model_manifest']
    if (manifest['parameters']['total'] != expected_parameters
            or manifest['architecture_sha256'] != saved['architecture_sha256']
            or manifest['tensors'] != saved['tensors']):
        raise ValueError('Native model architecture/shape/parameter manifest differs')
    model_digest = tensor_hash(model)
    if model_digest != state['model_tensor_sha256'] or sha(path) != digest:
        raise ValueError('Model tensor/checkpoint file changed during load')
    model.eval()
    return model, {'variant': 'A', 'checkpoint': str(path), 'checkpoint_sha256': digest,
                   'checkpoint_kind': kind, 'targets': state['counts']['targets'],
                   'step': state['step'], 'architecture_sha256': manifest['architecture_sha256'],
                   'parameters': manifest['parameters']['total'],
                   'data_order': c.get('data_order') if kind=='m57.resume_full.v1' else None,
                   'M57_new_targets': state['counts']['targets']-440000000 if kind=='m57.resume_full.v1' else 0,
                   'M57_new_targets_scope': 'Supervised presentations added in this phase, including explicit source-train replays; not a new-unique-token claim',
                   'M57_phase_step': state.get('phase_step') if kind=='m57.resume_full.v1' else 0,
                   'model_tensor_sha256_before': model_digest,
                   'optimizer_state_moved_to_GPU': False, 'production_activated': False}



def structural_metrics(prefix, suffix, domain):
    result = _structural_metrics(prefix, suffix, domain)
    result['nonempty_completion'] = bool(suffix.strip())
    result['prefix_AST_valid'] = None
    if domain == 'code':
        try:
            ast.parse(prefix)
            result['prefix_AST_valid'] = True
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            result['prefix_AST_valid'] = False
    return result


def aggregate_cases(rows):
    def summarize(values):
        def mean(key):
            numbers = [r['metrics'][key] for r in values if r['metrics'][key] is not None]
            return sum(numbers)/len(numbers) if numbers else None
        code = [r for r in values if r['domain'] == 'code']
        return {'cases': len(values), 'complete_cases': sum(r['case_complete'] for r in values),
                'actual_generated_tokens': sum(len(r['token_ids']) for r in values),
                **{f'mean_{key}': mean(key) for key in ('distinct_1', 'distinct_2', 'repeated_bigram_fraction')},
                **{f'{key}_rate': mean(key) for key in ('utf8_valid', 'eos_emitted', 'early_eos', 'utf8_malformed_sequence', 'utf8_truncated_suffix')},
                'terminal_punctuation_cases': sum(r['structural_completion']['terminal_text_punctuation'] for r in values),
                'python_ast_successes': sum(r['structural_completion']['python_ast_parse'] for r in code),
                'python_ast_trials': len(code),
                'empty_code_completions': sum(not r['structural_completion']['nonempty_completion'] for r in code),
                'prefix_AST_valid_trials': sum(r['structural_completion']['prefix_AST_valid'] for r in code),
                'context_fact_applicable_cases': sum(r['metrics'].get('context_fact_applicable',False) for r in values),
                'context_fact_first_word_correct': sum(r['metrics'].get('context_fact_first_word_correct') is True for r in values),
                'semantic_coherence_score': None}
    return {'all': summarize(rows),
            'by_mode': {m['mode']: summarize([r for r in rows if r['mode'] == m['mode']]) for m in MODES},
            'by_mode_domain': {m['mode']: {d: summarize([r for r in rows if r['mode'] == m['mode'] and r['domain'] == d])
                                          for d in ('ru', 'en')} for m in MODES},
            'scope': 'Case macro on actual samples, no cross-case ngrams. Undefined empty/one-token ratios stay null. AST/punctuation/repetition are not semantic coherence or correctness.'}


def grounded_context_metric(case, text):
    """First lexical answer word, evaluated only after literal generation."""
    import re
    if case.get('task') != 'context_fact':
        return {'context_fact_applicable': False, 'context_fact_first_word': None,
                'context_fact_first_word_correct': None}
    words = re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE)
    word = words[0] if words else ''
    return {'context_fact_applicable': True, 'context_fact_first_word': word,
            'context_fact_first_word_correct': word in case['acceptable_first_words'],
            'context_fact_scope': 'First lexical word versus visible-context answer, after generation only; no repair or semantic inference.'}
