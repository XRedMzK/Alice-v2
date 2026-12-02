"""Document-local, assistant-only SFT data. No historical files are mutated."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = 'alice.m68.roles-ru-literal.v1'


def serialize(messages):
    """Return a prefix and final answer; prior assistant turns remain context."""
    if not messages or len(messages) % 2 or messages[-1]['role'] != 'assistant':
        raise ValueError('Alternating user/assistant messages ending with assistant required')
    lines = []
    for i, message in enumerate(messages):
        expected = 'user' if i % 2 == 0 else 'assistant'
        if set(message) != {'role', 'content'} or message['role'] != expected:
            raise ValueError('Invalid role ordering')
        text = message['content']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Nonempty literal content required')
        label = 'Пользователь' if expected == 'user' else 'Алиса'
        if i < len(messages)-1:
            lines.append(label + ': ' + text)
        else:
            return '\n'.join(lines) + '\nАлиса: ', text


def encode_document(tokenizer, messages):
    """Explicit segmented BPE ABI: no token straddles prefix/answer boundary."""
    import numpy as np
    prompt, answer = serialize(messages)
    prefix = [tokenizer.bos_token_id, *tokenizer.encode_user_text(prompt)]
    response = tokenizer.encode_user_text(answer)
    tokens = prefix + response + [tokenizer.eos_token_id]
    inputs = np.asarray(tokens[:-1], dtype='<u2')
    labels = np.full(len(inputs), -100, dtype='<i4')
    begin = len(prefix)-1
    labels[begin:] = tokens[len(prefix):]
    assert int((labels == tokenizer.eos_token_id).sum()) == 1
    return dict(input_ids=inputs, labels=labels, prompt=prompt, response=answer,
                prompt_tokens=len(prefix), response_tokens=len(response),
                supervised_targets=len(response)+1)


class SFTCorpus:
    """Mmap reader; each returned item is exactly one independent document."""
    def __init__(self, path='data/m6_8/sft-v1', split='train', verify=True):
        import numpy as np
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = ROOT/self.path
        self.manifest = json.loads((self.path/'manifest.json').read_text())
        if self.manifest['template'] != TEMPLATE or split not in self.manifest['splits']:
            raise ValueError('Unknown immutable SFT template/split')
        info = self.manifest['splits'][split]
        if verify:
            for entry in info['files']:
                p = self.path/entry['path']
                with p.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if p.stat().st_size != entry['bytes'] or digest != entry['sha256']:
                    raise ValueError('SFT artifact digest changed: '+str(p))
        self.records = [json.loads(line) for line in (self.path/split/'records.jsonl').open()]
        self.inputs = np.memmap(self.path/split/'inputs.u16', mode='r', dtype='<u2')
        self.labels = np.memmap(self.path/split/'labels.i32', mode='r', dtype='<i4')
        self.offsets = np.memmap(self.path/split/'offsets.u64', mode='r', dtype='<u8')
        if len(self.offsets) != len(self.records)+1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.inputs) or len(self.inputs) != len(self.labels):
            raise ValueError('SFT offsets/arrays disagree')
        self.split = split

    def __len__(self):
        return len(self.records)

    def get_document(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        lo, hi = map(int, self.offsets[index:index+2]); record = self.records[index]
        return dict(input_ids=self.inputs[lo:hi], labels=self.labels[lo:hi],
                    record_id=record['id'], supervised_targets=record['supervised_targets'],
                    language=record['language'], family=record['family'], category=record['category'])

    def iter_documents(self):
        for index in range(len(self)):
            yield self.get_document(index)
