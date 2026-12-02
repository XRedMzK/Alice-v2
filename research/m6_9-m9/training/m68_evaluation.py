"""Frozen M68 behavior and language readouts; no answer is fed to free generation."""
from collections import Counter
from contextlib import contextmanager
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'docs/evidence/m6_8'
PROTOCOL = ROOT/'configs/m6_8/behavior_protocol_v1.json'
PROTOCOL_SHA = 'c58a6e3e6679df3849038ef50cc5aa1c70ad6452e51fb21f621c27149ff6fe0c'
HISTORICAL_PLAN = ROOT/'configs/m6_4/eval_plan_v2.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ref(path):
    path = Path(path).absolute()
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=sha(path))


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def load_protocol():
    if sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError('Frozen M68 behavior protocol changed')
    value = json.loads(PROTOCOL.read_text())
    if len(value['cases']) != 56 or value['max_new_tokens'] != 96:
        raise ValueError('Fixed 56-case/96-token protocol required')
    return value


def _code_score(case, text):
    """Interpret only one bounded pure arithmetic return AST; never exec generated code."""
    source = text.strip()
    if source.startswith('```python\n') and source.endswith('```'):
        source = source[len('```python\n'):-3].strip()
    elif source.startswith('```\n') and source.endswith('```'):
        source = source[4:-3].strip()
    try:
        tree = ast.parse(source)
        if len(list(ast.walk(tree))) > 80 or len(tree.body) != 1:
            return False
        function = tree.body[0]
        if not isinstance(function, ast.FunctionDef) or function.name != case['function']:
            return False
        if (function.decorator_list or function.returns or len(function.body) != 1
                or not isinstance(function.body[0], ast.Return) or function.args.defaults
                or function.args.kw_defaults or function.args.kwonlyargs
                or function.args.vararg or function.args.kwarg or function.args.posonlyargs):
            return False
        names = [arg.arg for arg in function.args.args]
        if any(arg.annotation for arg in function.args.args) or len(names) not in (1, 2):
            return False
        def expression(node, values, depth=0):
            if depth > 20:
                raise ValueError('Deep expression')
            if isinstance(node, ast.Name) and node.id in values:
                return values[node.id]
            if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 1000:
                return node.value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                value = expression(node.operand, values, depth+1)
                return -value if isinstance(node.op, ast.USub) else value
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                a, b = expression(node.left, values, depth+1), expression(node.right, values, depth+1)
                value = a+b if isinstance(node.op, ast.Add) else (a-b if isinstance(node.op, ast.Sub) else a*b)
                if not math.isfinite(value) or abs(value) > 1e9:
                    raise ValueError('Out-of-bounds arithmetic')
                return value
            raise ValueError('Unsupported generated AST')
        for inputs, expected in case['tests']:
            args = inputs if isinstance(inputs, list) else [inputs]
            if len(args) != len(names) or expression(function.body[0].value, dict(zip(names, args))) != expected:
                return False
        return True
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
        return False


def objective_score(case, text):
    category = case['category']; expected = case.get('expected')
    output = text.strip()
    words = re.findall(r'[\w-]+', output, re.UNICODE)
    result = dict(applicable=expected is not None or category == 'code', exact_correct=None,
                  context_first_word_correct=None, uncertainty_keyword=None)
    if expected is not None:
        result['exact_correct'] = output == expected
    if category in ('context_fact', 'multi_turn_context'):
        first = re.findall(r'[\w-]+', expected, re.UNICODE)
        result['context_first_word_correct'] = bool(words and first and words[0].casefold() == first[0].casefold())
    if category == 'code':
        result['exact_correct'] = _code_score(case, text)
    if category == 'fresh_session':
        result['uncertainty_keyword'] = bool(re.search(r'не знаю|не сообщил|нет.{0,25}информац|уточни|do not know|don.t know|not.{0,25}provided|please provide', output, re.I))
    result['assistant_role_repeated'] = 'Алиса:' in text
    result['user_role_generated'] = 'Пользователь:' in text
    result['full_prompt_echoed'] = case['messages'][-1]['content'] in text
    return result


def _fourgrams(tokens):
    literal = [t for t in tokens if t >= 7]
    grams = [tuple(literal[i:i+4]) for i in range(max(0, len(literal)-3))]
    return dict(fourgram_positions=len(grams), repeated_fourgram_positions=len(grams)-len(set(grams)),
                repeated_fourgram_fraction=(len(grams)-len(set(grams)))/len(grams) if grams else None)


def generate_record(model, prompt_ids, *, backend='chunk', precision='bf16', temperature=0.,
                    top_p=1., seed=5157, max_new_tokens=96, time_limit_s=90., check=None):
    """Native sampling policy, full-prefix logits each step, no cache/oracle/length forcing."""
    import torch
    from training.m68_inference import full_prefix
    device = next(model.parameters()).device
    current = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    if current.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError('Prompt plus reserve exceeds actual native context')
    allowed = torch.ones(model.config.vocab_size, device=device, dtype=torch.bool)
    allowed[[0, 1, 3, 4, 5]] = False
    generator = torch.Generator(device=device).manual_seed(seed)
    tokens, steps = [], []; started = time.monotonic(); reason = 'max_new_tokens'
    for step in range(max_new_tokens):
        if check: check()
        if time.monotonic()-started >= time_limit_s:
            reason = 'time_limit'; break
        output = full_prefix(model, current, dispatch=backend, precision=precision, logits_to_keep=1)
        if check: check()
        if time.monotonic()-started >= time_limit_s:
            reason = 'time_limit'; break
        logits = output[0, -1].float()
        if logits.shape != (32768,) or not bool(torch.isfinite(logits[allowed]).all()):
            raise FloatingPointError('Invalid full-prefix logits')
        scores = logits.masked_fill(~allowed, -torch.inf)
        if temperature == 0:
            token = scores.argmax()
        else:
            scaled = ((scores.double()-scores[allowed].max().double())/temperature).float()
            values, indices = scaled.sort(descending=True)
            probabilities = values.softmax(-1)
            previous_mass = probabilities.cumsum(-1)-probabilities
            probabilities = probabilities.masked_fill(previous_mass >= top_p, 0)
            probabilities = probabilities/probabilities.sum()
            token = indices[torch.multinomial(probabilities, 1, generator=generator)].reshape(())
        token_id = int(token.item())
        top_values, top_indices = logits.topk(5)
        steps.append(dict(step=step, prefix_tokens=current.shape[1], selected_id=token_id,
            selected_logit=float(logits[token_id]), EOS_logit=float(logits[2]),
            EOS_probability=float(torch.exp(logits[2]-torch.logsumexp(logits, -1))),
            EOS_allowed_probability=float(torch.exp(scores[2]-torch.logsumexp(scores, -1))),
            EOS_rank_all=int((logits > logits[2]).sum())+1,
            EOS_rank_allowed=int((scores > scores[2]).sum())+1,
            STOP_logit=float(logits[6]), top5_ids=top_indices.tolist(), top5_logits=top_values.tolist()))
        tokens.append(token_id)
        if token_id in (2, 6):
            reason = 'eos' if token_id == 2 else 'stop'; break
        current = torch.cat((current, token.reshape(1, 1)), 1)
        del output, logits, scores
    return dict(token_ids=tokens, steps=steps, stop_reason=reason, elapsed_s=time.monotonic()-started,
                cache_used=False, backend=backend, precision=precision)


def behavior_summary(rows):
    def measure(subset):
        objective = [r for r in subset if r['objective']['applicable']]
        contexts = [r for r in subset if r['objective']['context_first_word_correct'] is not None]
        grams = sum(r['metrics']['fourgram_positions'] for r in subset)
        repeats = sum(r['metrics']['repeated_fourgram_positions'] for r in subset)
        return dict(cases=len(subset), EOS=sum(r['stop_reason']=='eos' for r in subset),
            STOP=sum(r['stop_reason']=='stop' for r in subset),
            max_tokens=sum(r['stop_reason']=='max_new_tokens' for r in subset),
            generated_tokens=sum(len(r['token_ids']) for r in subset), objective_cases=len(objective),
            objective_correct=sum(r['objective']['exact_correct'] is True for r in objective),
            context_cases=len(contexts), context_first_word_correct=sum(r['objective']['context_first_word_correct'] for r in contexts),
            repeated_fourgram_fraction=repeats/grams if grams else None,
            prompt_echoes=sum(r['objective']['full_prompt_echoed'] for r in subset),
            generated_user_roles=sum(r['objective']['user_role_generated'] for r in subset))
    return dict(all=measure(rows), by_mode={m:measure([r for r in rows if r['mode']==m]) for m in ('greedy','top_p')},
                by_category={c:measure([r for r in rows if r['category']==c]) for c in sorted({r['category'] for r in rows})})


def _backend_wrapper(model, backend, precision):
    import torch
    from training.m68_inference import full_prefix
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.inner = model
        def forward(self, ids, **kwargs):
            return full_prefix(self.inner, ids, dispatch=backend, precision=precision, **kwargs)
    return Wrapper()


@contextmanager
def _capture_EOS(model, panels, output, label, batch_size=8):
    expected = []
    for name, data in panels.panels.items():
        for start in range(0, len(data), batch_size):
            expected.append((name, [data.window(i) for i in range(start, min(start+batch_size, len(data)))]))
    cursor = 0
    def hook(_module, args, logits):
        nonlocal cursor
        import torch
        name, rows = expected[cursor]; cursor += 1
        for i, row in enumerate(rows):
            positions = torch.nonzero(row['targets']==2).flatten().tolist()
            for pos in positions:
                scores = logits[i, pos].detach().float(); eos = scores[2]
                output.append(dict(panel=label+'/'+name, doc_id=row['meta']['doc_id'],
                    domain=row['meta']['domain'], position=pos,
                    EOS_logit=float(eos), EOS_rank=int((scores>eos).sum())+1,
                    EOS_probability=float(torch.exp(eos-torch.logsumexp(scores,-1))),
                    EOS_argmax=bool(int(scores.argmax())==2)))
    handle = model.register_forward_hook(hook)
    try:
        yield
        if cursor != len(expected): raise ValueError('EOS panel forward count differs')
    finally:
        handle.remove()


def language_readout(model, directory, *, backend='chunk', precision='bf16', check=None):
    from training.m64_eval import (load_plan, safe_panels, IndependentPanels, _checked_ref,
        RawForwardWriter, capture_panels, evaluate_independent)
    from training.m55_evaluation import evaluate_panels
    from training.m57_evaluation import evaluate_narrative
    from training.m53_diagnostics import measure
    from training.m67_evaluation import _context_buckets
    from scripts.run_m64_eval import education_subset
    plan, _ = load_plan(HISTORICAL_PLAN); ordinary, narrative, ancestry = safe_panels(plan)
    independent = IndependentPanels(_checked_ref(plan['independent_manifest']))
    wrapped = _backend_wrapper(model, backend, precision); wrapped.eval()
    writer = RawForwardWriter(directory/'targets-raw'); eos = []; result = {}
    for name, panels, evaluator in [('ordinary', ordinary, evaluate_panels),
                                     ('narrative', narrative, evaluate_narrative),
                                     ('independent', independent, evaluate_independent)]:
        with capture_panels(wrapped, panels, writer, name, 8), _capture_EOS(wrapped, panels, eos, name, 8):
            result[name] = evaluator(wrapped, panels, device=next(model.parameters()).device, batch_size=8, check=check)
    primary_names = result['ordinary']['selection_panels']
    primary = [r for r in result['ordinary']['window_records'] if r['panel'] in primary_names]
    result.update(macro_ce=result['ordinary']['primary_ce'],
        by_domain={d:v['ce'] for d,v in result['ordinary']['by_domain_primary'].items()},
        primary_micro=measure(sum(r['nll_sum'] for r in primary),sum(r['targets'] for r in primary),sum(r['bytes'] for r in primary)),
        narrative_ce=result['narrative']['primary_ce'], context_buckets=_context_buckets(writer, primary_names),
        education=education_subset(plan,result['independent']), EOS_positions=eos,
        target_arrays=ref(writer.root/'index.jsonl'), frozen_plan=ref(HISTORICAL_PLAN), ancestry=plan['ancestry'])
    write_new(directory/'language.json', result)
    return result


def reference_EOS_readout(model, cases, tokenizer, *, backend='chunk', precision='bf16', check=None):
    """Teacher forced ends, clearly separate from autoregressive generation success."""
    import torch
    from training.m68_inference import full_prefix
    rows = []
    for case in cases:
        if check: check()
        response = case.get('reference_response')
        if response is None: continue
        ids = [1]+tokenizer.encode_user_text(case['prompt'])+tokenizer.encode_user_text(response)
        logits = full_prefix(model,torch.tensor([ids],device=next(model.parameters()).device),
                             dispatch=backend,precision=precision,logits_to_keep=1)[0,0].float()
        nll = float(torch.logsumexp(logits,-1)-logits[2])
        rows.append(dict(id=case['id'], category=case['category'],language=case['language'],
            reference_response=response, tokens_before_EOS=len(ids), EOS_NLL=nll,
            EOS_probability=math.exp(-nll), EOS_rank=int((logits>logits[2]).sum())+1,
            EOS_argmax=bool(int(logits.argmax())==2)))
    return dict(cases=len(rows),mean_EOS_CE=sum(r['EOS_NLL'] for r in rows)/len(rows),
                EOS_argmax=sum(r['EOS_argmax'] for r in rows),rows=rows,
                scope='Independent manually/oracle verified reference answers visible only for teacher-forced EOS scoring; never supplied to free generation.')


def evaluate(model, output_dir, *, check=None, backend='chunk', precision='bf16',
             include_language=True, include_behavior=True, include_historical=False):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec, generation_metrics, sampling_cases
    from training.m64_eval import load_plan, generation_diagnostics, aggregate_generations
    from training.checkpoint import capture_rng, restore_rng
    from training.engine import _state_equal
    from training.m51_engine import tensor_hash
    directory = Path(output_dir).absolute()
    if directory.resolve()!=directory or not directory.is_relative_to(EVIDENCE) or directory.exists():
        raise ValueError('New literal M68 evidence readout directory required')
    if next(model.parameters()).device.type != 'cuda' or model.bridge_reader is not None:
        raise ValueError('Real CUDA native model with Bridge OFF required')
    protocol = load_protocol(); directory.mkdir(parents=True)
    tokenizer = NativeTokenizer(ROOT/protocol['tokenizer']['path']); codec = ByteLevelCodec(tokenizer.path)
    device = next(model.parameters()).device; rng = capture_rng(device); was_training = model.training
    before = tensor_hash(model); started = time.monotonic(); result = dict(kind='alice.m68.readout.v1',
        passed=False, backend=backend, precision=precision, protocol=ref(PROTOCOL), model_tensor_sha256=before,
        optimizer_updates=0, production_activated=False, closed_test_opened=False, Bridge=False, Memory=False,
        inference_limitation='Historical M652 cross-dispatch/cache/FP32 gate FAIL remains unless independently requalified.')
    model.eval(); failure = None
    try:
        if include_language:
            result['language'] = language_readout(model,directory,backend=backend,precision=precision,check=check)
            result.update(macro_ce=result['language']['macro_ce'], by_domain=result['language']['by_domain'],
                          narrative_ce=result['language']['narrative_ce'])
        if include_behavior:
            rows=[]; path=directory/'behavior_generations.jsonl'
            with path.open('x') as stream:
                for case in protocol['cases']:
                    prompt_ids=[1]+tokenizer.encode_user_text(case['prompt'])
                    for settings in protocol['modes']:
                        raw=generate_record(model,prompt_ids,backend=backend,precision=precision,
                            max_new_tokens=protocol['max_new_tokens'],time_limit_s=protocol['max_wall_s_per_case'],
                            check=check,**{k:settings[k] for k in ('temperature','top_p','seed')})
                        literal=codec.literal_bytes(raw['token_ids']);text=literal.decode('utf-8',errors='replace')
                        row={**case,**settings,**raw,'prompt_ids':prompt_ids,'text':text,
                            'raw_literal_bytes_hex':literal.hex(),'objective':objective_score(case,text),
                            'metrics':{**generation_metrics(raw['token_ids'],codec,stop_reason=raw['stop_reason'],max_new_tokens=96),**_fourgrams(raw['token_ids'])}}
                        rows.append(row);stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
                        if raw['stop_reason'] not in ('eos','stop','max_new_tokens'):
                            raise TimeoutError('Partial behavior generation retained; no reroll')
            result['behavior']={**behavior_summary(rows),'records':ref(path)}
            result['reference_EOS']=reference_EOS_readout(model,protocol['cases'],tokenizer,backend=backend,precision=precision,check=check)
            write_new(directory/'reference_EOS.json',result['reference_EOS'])
        if include_historical:
            plan, old=load_plan(HISTORICAL_PLAN);rows=[];path=directory/'historical_generations.jsonl'
            with path.open('x') as stream:
                for case in sampling_cases({**old,'modes':plan['modes']}):
                    raw=generate_record(model,case['prompt_ids'],backend=backend,precision=precision,
                        temperature=case['temperature'],top_p=case['top_p'],seed=case['seed'],check=check)
                    literal=codec.literal_bytes(raw['token_ids']);text=literal.decode('utf-8',errors='replace')
                    row={**case,**raw,'prompt_text':case['text'],'text':text,'raw_literal_bytes_hex':literal.hex(),
                        'case_complete':raw['stop_reason'] in ('eos','stop','max_new_tokens'),
                        'metrics':{**generation_metrics(raw['token_ids'],codec,stop_reason=raw['stop_reason'],max_new_tokens=96),**generation_diagnostics(case,raw['token_ids'],text)}}
                    # Historical aggregate requires punctuation diagnostics.
                    from training.m57_generation import structural_metrics
                    row['structural_completion']=structural_metrics(case['text'],text,case['domain'])
                    rows.append(row);stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
                    if not row['case_complete']:raise TimeoutError('Partial historical generation retained')
            result['historical']={**aggregate_generations(rows),'records':ref(path)}
        result['status']='complete'
    except BaseException as error:
        failure=error;result.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
    finally:
        model.train(was_training);restore_rng(rng,device)
        result.update(RNG_restored=_state_equal(rng,capture_rng(device)),
            model_unchanged=tensor_hash(model)==before,training_mode_restored=model.training==was_training,
            wall_s=time.monotonic()-started)
        result['passed']=result.get('status')=='complete' and result['RNG_restored'] and result['model_unchanged'] and result['training_mode_restored']
        write_new(directory/'readout.json',result)
    if failure:raise failure
    if not result['passed']:raise RuntimeError('Evaluation altered caller state')
    return result
