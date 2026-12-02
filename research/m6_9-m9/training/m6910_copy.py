"""Standalone raw-input spans, pointer readout and exact extractor for M6.9.10.

This module is deliberately unconnected to AliceNativeCore's generation route.
Only experiment callers decide when to extract. Spans always refer to original
UTF-8 bytes, even when a BPE piece overlaps a boundary of the selected span.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
import math
import re

import torch
from torch import nn

from training.m52_generation import ByteLevelCodec


NONCOPY_STATUSES = ('absent', 'ambiguous', 'unsupported')
FEATURE_COUNT = 8
MAX_SPAN_WORDS = 6
MAX_SPAN_BYTES = 128
PREFIX = 'Пользователь: '
SUFFIX = '\nАлиса: '
_ATOM = re.compile(r'\w+(?:[\'’\-]\w+)*|[^\w\s]', re.UNICODE)
_HEADERS = {'Records:': 'en', 'Записи:': 'ru'}
_QUESTIONS = {
    'en': re.compile(r'Question:\s+What is the value for\s+(.+)\?'),
    'ru': re.compile(r'Вопрос:\s+Каково значение для\s+(.+)\?'),
}


class ByteAlignmentError(ValueError):
    """The immutable BPE pieces could not be matched to the serialized bytes."""


@dataclass(frozen=True, slots=True)
class Span:
    start_byte: int
    end_byte: int
    start_token: int
    end_token: int
    features: tuple[float, ...]

    @property
    def byte_range(self):
        return self.start_byte, self.end_byte


@dataclass(frozen=True, slots=True)
class PreparedCopy:
    raw: str
    prompt: str
    ids: tuple[int, ...]
    candidates: tuple[Span, ...]
    query_index: int
    raw_bytes: bytes

    def copy(self, index):
        lo, hi = self.candidates[index].byte_range
        return self.raw_bytes[lo:hi].decode('utf-8', errors='strict')


@dataclass(frozen=True, slots=True)
class Output:
    status: str
    text: str = ''
    span: tuple[int, int] | None = None
    span_index: int | None = None
    confidence: float | None = None
    absent_probability: float | None = None
    absence_logit_margin: float | None = None


@lru_cache(maxsize=4)
def _codec(path):
    return ByteLevelCodec(path)


def _byte_offsets(text):
    return tuple(accumulate((len(char.encode('utf-8')) for char in text), initial=0))


def render_prompt(raw):
    """Use the established Alice user/assistant prefix with no answer appended."""
    if not isinstance(raw, str):
        raise TypeError('Expected raw input text')
    return PREFIX + raw + SUFFIX


def _token_ends(ids, rendered, codec):
    try:
        pieces = tuple(codec.pieces[token] for token in ids)
    except KeyError as exc:
        raise ByteAlignmentError('Literal input encoded a protocol token or unknown BPE piece') from exc
    if any(not piece for piece in pieces) or b''.join(pieces) != rendered:
        raise ByteAlignmentError('BPE pieces do not reconstruct the exact input bytes')
    return tuple(accumulate(map(len, pieces)))


def prepare_prompt(raw, tokenizer, codec=None, *, max_span_words=MAX_SPAN_WORDS, max_span_bytes=MAX_SPAN_BYTES):
    """Enumerate observed lexical/punctuation spans across all lines of raw input.

    Word atoms include interior apostrophes and hyphens. Other non-space symbols
    each contribute one atom. A candidate starts/ends at atom boundaries, stays
    within one line and uses at most the declared atom and byte budgets. Internal
    whitespace is preserved. All spans use the same rule, including in questions
    and malformed inputs. We neither select rows nor identify the query's key.
    """
    if type(max_span_words) is not int or max_span_words < 1 or type(max_span_bytes) is not int or max_span_bytes < 1:
        raise ValueError('Span budgets must be positive integers')
    codec = _codec(str(tokenizer.path)) if codec is None else codec
    if codec.sha256 != tokenizer.artifact_hash:
        raise ByteAlignmentError('Tokenizer and byte codec have different artifacts')
    prompt = render_prompt(raw)
    pid = tuple(tokenizer.encode_user_text(prompt))
    ends = _token_ends(pid, prompt.encode('utf-8'), codec)
    raw_bytes = raw.encode('utf-8', errors='strict')
    offsets = _byte_offsets(raw)
    wrapper_bytes = len(PREFIX.encode('utf-8'))
    span_records = []
    char_offset = 0
    for line in raw.splitlines(keepends=True):
        atoms = tuple(_ATOM.finditer(line))
        # Whitespace-only input or lines produce no candidates.
        for first, first_atom in enumerate(atoms):
            char_lo = first_atom.start()
            byte_lo = offsets[char_offset + char_lo]
            absolute_lo = wrapper_bytes + byte_lo
            token_lo = bisect_right(ends, absolute_lo)
            token_lo_first = ends[token_lo - 1] if token_lo else 0
            left_overlap = (absolute_lo - token_lo_first) / (ends[token_lo] - token_lo_first)
            after_separator = first > 0 and atoms[first - 1][0][-1] in '=：:→—>|「«'
            for last in range(first, min(len(atoms), first + max_span_words)):
                char_hi = atoms[last].end()
                byte_hi = offsets[char_offset + char_hi]
                absolute_hi = wrapper_bytes + byte_hi
                span_bytes = byte_hi - byte_lo
                if span_bytes > max_span_bytes:
                    break
                token_hi = bisect_left(ends, absolute_hi)
                token_hi_first = ends[token_hi - 1] if token_hi else 0
                right_overlap = (ends[token_hi] - absolute_hi) / (ends[token_hi] - token_hi_first)
                before_separator = last + 1 == len(atoms) or atoms[last + 1][0][0] in ',.;，。；»」'
                features = (
                    (last - first + 1) / max_span_words,
                    span_bytes / max_span_bytes,
                    min(16, token_hi - token_lo + 1) / 16,
                    byte_lo / max(1, len(raw_bytes)),
                    left_overlap,
                    right_overlap,
                    float(after_separator),
                    float(before_separator),
                )
                # BOS occupies index 0. Token start/end are half-open indices
                # in the exact ids passed to Core, not offsets into raw text.
                span_records.append(Span(byte_lo, byte_hi, token_lo + 1, token_hi + 2, features))
        char_offset += len(line)
    return PreparedCopy(raw, prompt, (tokenizer.bos_token_id, *pid), tuple(span_records), len(pid), raw_bytes)


def span_tensors(hidden, prepared_batch):
    """Pool inclusive overlap with prefix sums from one frozen [B,T,H] layer."""
    if hidden.ndim != 3 or hidden.shape[0] != len(prepared_batch) or not prepared_batch:
        raise ValueError('Hidden states and prepared batch do not align')
    device = hidden.device
    length = hidden.shape[1]
    lengths = [len(row.candidates) for row in prepared_batch]
    capacity = max(lengths)
    indices = torch.arange(len(prepared_batch), device=device)
    query_ids = [row.query_index for row in prepared_batch]
    if any(index >= length for index in query_ids):
        raise ValueError('Hidden states do not cover the full serialized prompt')
    query = hidden[indices, torch.as_tensor(query_ids, device=device)].float()
    if not capacity:
        spans = query.new_zeros((len(prepared_batch), 0, hidden.shape[-1] + FEATURE_COUNT))
        mask = torch.zeros((len(prepared_batch), 0), device=device, dtype=torch.bool)
        return query, spans, mask
    starts, ends, features = [], [], []
    for row, count in zip(prepared_batch, lengths, strict=True):
        starts.append([span.start_token for span in row.candidates] + [0] * (capacity - count))
        ends.append([span.end_token for span in row.candidates] + [0] * (capacity - count))
        features.append([span.features for span in row.candidates] + [(0.,) * FEATURE_COUNT] * (capacity - count))
        if row.query_index + 1 != len(row.ids) or any(span.end_token > row.query_index + 1 for span in row.candidates):
            raise ValueError('A span crosses the serialized prompt boundary')
    start = torch.as_tensor(starts, device=device)
    end = torch.as_tensor(ends, device=device)
    mask = start < end
    cumulative = torch.cat((hidden.new_zeros((hidden.shape[0], 1, hidden.shape[-1])).float(),
                            hidden.float().cumsum(dim=1)), dim=1)
    total = cumulative[indices[:, None], end] - cumulative[indices[:, None], start]
    pooled = total / (end - start).clamp_min(1).unsqueeze(-1)
    raw_features = torch.as_tensor(features, device=device, dtype=pooled.dtype)
    return query, torch.cat((pooled, raw_features), dim=-1), mask


class PointerHead(nn.Module):
    """Small position-scoring readout; three learned alternative decisions."""

    def __init__(self, hidden_size, projection=96):
        super().__init__()
        if hidden_size < 1 or projection < 1:
            raise ValueError('Pointer dimensions must be positive')
        self.hidden_size = hidden_size
        self.projection = projection
        self.query = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, projection), nn.GELU())
        self.key = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, projection), nn.GELU())
        self.shape_projection = nn.Linear(FEATURE_COUNT, projection, bias=False)
        self.span_prior = nn.Linear(FEATURE_COUNT, 1)
        self.noncopy = nn.Linear(projection, len(NONCOPY_STATUSES))

    def forward(self, query, pooled_spans, candidate_mask):
        if (query.ndim != 2 or pooled_spans.ndim != 3 or query.shape[0] != pooled_spans.shape[0]
                or query.shape[-1] != self.hidden_size or pooled_spans.shape[-1] != self.hidden_size + FEATURE_COUNT
                or candidate_mask.shape != pooled_spans.shape[:2] or candidate_mask.dtype != torch.bool):
            raise ValueError('Pointer input and mask geometry differ')
        q = self.query(query.float())
        shape = pooled_spans[..., self.hidden_size:].float()
        k = self.key(pooled_spans[..., :self.hidden_size].float()) + self.shape_projection(shape)
        scores = (q.unsqueeze(1) * k).sum(-1) / math.sqrt(self.projection) + self.span_prior(shape).squeeze(-1)
        return torch.cat((scores.masked_fill(~candidate_mask, -torch.inf), self.noncopy(q)), dim=-1)


def supervision(prepared, status, spans):
    """Find acceptable positions. For status labels, use batch-stable negative indices."""
    if status in NONCOPY_STATUSES:
        if spans:
            raise ValueError('An alternative status cannot have gold byte spans')
        return (NONCOPY_STATUSES.index(status) - len(NONCOPY_STATUSES),)
    if status != 'value' or not spans:
        raise ValueError('Answerable supervision requires at least one explicit gold span')
    expected = set()
    for lo, hi in spans:
        if not 0 <= lo < hi <= len(prepared.raw_bytes):
            raise ValueError('Gold byte span is outside the raw prompt')
        try:
            prepared.raw_bytes[lo:hi].decode('utf-8', errors='strict')
        except UnicodeDecodeError as exc:
            raise ByteAlignmentError('Gold span crosses an original UTF-8 character boundary') from exc
        expected.add((lo, hi))
    return tuple(index for index, span in enumerate(prepared.candidates) if span.byte_range in expected)


def pointer_loss(logits, targets):
    """Cross-entropy on positions, marginalizing all valid repeated-record spans."""
    if logits.ndim != 2 or logits.shape[0] != len(targets) or not targets or any(not labels for labels in targets):
        raise ValueError('Pointer loss requires available supervised targets for every row')
    width = max(map(len, targets))
    classes = logits.shape[-1]
    if any(not -len(NONCOPY_STATUSES) <= label < classes - len(NONCOPY_STATUSES)
           for row in targets for label in row):
        raise ValueError('Invalid candidate or status label')
    labels = torch.as_tensor([[label % classes for label in row] + [0] * (width - len(row)) for row in targets],
                             device=logits.device)
    present = torch.arange(width, device=logits.device) < torch.as_tensor(list(map(len, targets)), device=logits.device)[:, None]
    matched = logits.gather(1, labels).masked_fill(~present, -torch.inf)
    return (logits.logsumexp(1) - matched.logsumexp(1)).mean()


def pointer_scores(prepared, logits):
    """Return the actual candidate scores and the final status logits without batch padding."""
    if torch.is_tensor(logits):
        logits = logits.detach().float().cpu().tolist()
    count = len(prepared.candidates)
    if len(logits) < count + len(NONCOPY_STATUSES):
        raise ValueError('Missing candidates in model logits')
    scores = tuple(float(x) for x in (*logits[:count], *logits[-len(NONCOPY_STATUSES):]))
    if not all(math.isfinite(x) for x in scores):
        raise ValueError('Invalid score for a real pointer candidate')
    return scores


def _softmax(logits):
    offset = max(logits)
    weights = [math.exp(value - offset) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def decode_pointer(prepared, logits, *, absence_margin=0.):
    """Choose absent if its logit clears the strongest alternative by the threshold.

    The reported absent probability is from unshifted logits. Confidence is the
    selected class probability after subtracting the threshold from absent's logit.
    Other classes and byte positions are compared unchanged; first position wins
    an otherwise equal span score. No parsing or answer metadata is used.
    """
    if not math.isfinite(absence_margin):
        raise ValueError('The absence threshold must be finite')
    scores = pointer_scores(prepared, logits)
    absent = len(prepared.candidates)
    competitor = max((i for i in range(len(scores)) if i != absent), key=scores.__getitem__)
    margin = scores[absent] - scores[competitor]
    index = absent if margin >= absence_margin else competitor
    shifted = list(scores)
    shifted[absent] -= absence_margin
    confidence = _softmax(shifted)[index]
    absence_probability = _softmax(scores)[absent]
    if index < absent:
        return Output('value', prepared.copy(index), prepared.candidates[index].byte_range, index, confidence,
                      absence_probability, margin)
    return Output(NONCOPY_STATUSES[index - absent], confidence=confidence, absent_probability=absence_probability,
                  absence_logit_margin=margin)


def extract(raw):
    """Exact-key baseline for the declared bilingual record grammar.

    One header, then nonblank `KEY = VALUE` lines, then one matching question.
    Whitespace around fields is syntax. Value bytes between these boundaries are
    retained, with no normalization, case-folding or comparison to gold records.
    A duplicate key with one literal value is permitted. A conflict reports
    ambiguity. Unknown or damaged grammar reports unsupported.
    """
    if not isinstance(raw, str):
        raise TypeError('Expected raw input text')
    blank = Output('unsupported')
    offsets = _byte_offsets(raw)
    lines = []
    start = 0
    for line in raw.splitlines(keepends=True):
        if line.strip():
            lines.append((start, line))
        start += len(line)
    headings = [index for index, (_, line) in enumerate(lines) if line.strip() in _HEADERS]
    if len(headings) != 1 or len(lines) - headings[0] < 3:
        return blank
    header = headings[0]
    language = _HEADERS[lines[header][1].strip()]
    question = _QUESTIONS[language].fullmatch(lines[-1][1].strip())
    if not question or not question[1].strip():
        return blank
    query = question[1].strip()
    found = []
    for start, line in lines[header + 1:-1]:
        left, sep, right = line.partition('=')
        key, value = left.strip(), right.strip()
        if not sep or not key or not value:
            return blank
        if key == query:
            lo = start + len(left) + len(sep) + (len(right) - len(right.lstrip()))
            found.append((value, (offsets[lo], offsets[lo + len(value)])))
    if not found:
        return Output('absent')
    if len({value for value, _ in found}) > 1:
        return Output('ambiguous')
    value, span = found[0]
    return Output('value', value, span)


def score_extraction(raw, output, *, expected_status, expected_text='', gold_spans=()):
    """Report end-to-end answer, exact target position and actual copied byte fidelity."""
    if expected_status not in ('value', *NONCOPY_STATUSES):
        raise ValueError('Unknown gold decision')
    exact = output.status == expected_status
    if output.status == 'value':
        exact = exact and output.text == expected_text
    fidelity = None
    if output.span is not None:
        data = raw.encode('utf-8', errors='strict')
        lo, hi = output.span
        fidelity = 0 <= lo < hi <= len(data) and data[lo:hi] == output.text.encode('utf-8')
    right_position = output.span in {tuple(span) for span in gold_spans} if expected_status == 'value' else None
    return {'exact': bool(exact), 'correct_span': right_position, 'byte_fidelity': fidelity}
