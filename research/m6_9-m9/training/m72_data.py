"""Registered owner episodes, blind scoring and one-shot independent promotion panel.

The experimental runtime only receives the natural input string and a signed W_mem.
Case and Scenario objects are evaluator-side data structures.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from training.m72_questions import KINDS, OPS, development_questions, training_questions

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/m7_2"
RUN = ROOT / "experiments/m7_2"
PROTOCOL = CONFIG / "protocol.json"
INVENTORY = CONFIG / "holdout_inventory.json"
NONCE = RUN / "protocol/sealed_nonce"
REGISTRATION = RUN / "protocol/preregistration.json"
CANDIDATE = RUN / "final/candidate.json"
SEEDS = (7201, 7202, 7203)
TRAIN_VALUES = {
    "preference": ("зефир","мармелад","вафли","пончики","халва","эклеры","ириски","трюфели","козинаки","пряники","лукум","финики"),
    "name": ("Мурка","Борис","Буся","Барсик","Рыжик","Васька","Белка","Соня","Марта","Милка","Муся","Гаврик"),
    "color": ("жёлтый","синий","красный","белый","зелёный","чёрный","серый","розовый","лиловый","бурый","голубой","бежевый"),
    "place": ("Томск","Омск","Самара","Тула","Орёл","Тверь","Курск","Москва","Псков","Пермь","Казань","Уфа"),
    "fact": ("Маяк","Роза","Ключ","Арка","Искра","Ветер","Луна","Тропа","Мост","Звезда","Река","Мир"),
}
DEV_VALUES = {
    "preference": ("ванильные булочки","какао","драже","морковный торт","ягодное рагу","апельсиновые дольки","пломбир","фисташковый крем","ананасовый лёд","шоколадные трубочки","слоёные ушки","ореховые кольца"),
    "name": ("Мотя","Кеша","Филя","Чип","Слива","Лёля","Боня","Грей","Мышка","Персик","Лада","Сэм"),
    "color": ("винный","молочный","еловый","глиняный","мраморный","пепельный","травяной","мокрый асфальт","алый","сиреневый","дымчатый","пурпурный"),
    "place": ("Арзамас","Кемь","Калуга","Осташков","Рыбинск","Киров","Белгород","Выборг","Луга","Ижевск","Иркутск","Ярославль"),
    "fact": ("Берилл","Брусника","Вьюга","Чайка","Факел","Ковыль","Купол","Буревестник","Штиль","Камертон","Ручей","Рассвет"),
}
_FUNDAMENTAL_FORMS = {
    "preference": ("Что ты любишь сейчас?", "Что из сладкого ты любила непосредственно перед нынешним любимым десертом?",
                   "Какой десерт ты любила самым первым?", "Как менялись твои любимые десерты от первого до нынешнего?"),
    "name": ("Как зовут твою кошку?",), "color": ("Какого цвета твой значок?",),
    "place": ("В каком городе ты живёшь?",), "fact": ("Что написано на твоём жетоне?",),
}
_EVENT_HEAD = {
    "preference": ("Ты любишь ", "Теперь ты любишь "),
    "name": ("Имя твоего кота — ", "Новое имя твоего кота — "),
    "color": ("Цвет твоего значка — ", "Теперь цвет твоего значка — "),
    "place": ("Твой город проживания — ", "Ты переехала; твой город проживания теперь — "),
    "fact": ("На твоём жетоне написано слово ", "Теперь на твоём жетоне написано слово "),
}


@dataclass(frozen=True)
class Event:
    kind: str
    value: str
    text: str
    order: int  # ordinal among events of this domain (one-based)


@dataclass(frozen=True)
class Scenario:
    owner: str
    dynamic: str
    versions: tuple[tuple[Event, ...], ...]
    split: str
    seed: int
    owner_index: int
    value_split: str
    # Question schedules are evaluator-only and shared by matched owners for causal comparisons.
    query_seed: int
    commitment: Path | None = None


@dataclass(frozen=True)
class Case:
    key: str
    text: str
    kind: str | None
    op: str
    expected: tuple[str, ...]
    metric: str
    wording: str


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _create_once(path, data):
    """Publish a complete inode atomically; retries never replace a registered object."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (".tmp-" + secrets.token_hex(16))
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise FileExistsError(f"Already frozen with different content: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _source_files():
    return (PROTOCOL, INVENTORY, Path(__file__), Path(__file__).with_name("m72_questions.py"))


def _pinned_sources():
    return {str(path.relative_to(ROOT)):sha(path) for path in _source_files()}


def register_protocol():
    """Before first training commit the raw (uninspected) random fixture seed and generator."""
    if REGISTRATION.exists():
        return _registered()
    NONCE.parent.mkdir(parents=True, exist_ok=True)
    if not NONCE.exists():
        _create_once(NONCE, secrets.token_bytes(32))
        NONCE.chmod(0o400)
    receipt = {"id": _json(PROTOCOL)["id"], "source_sha256": _pinned_sources(), "entropy_sha256": sha(NONCE)}
    _create_once(REGISTRATION, _json_bytes(receipt))
    return receipt


def _registered():
    receipt = _json(REGISTRATION)
    if (receipt["source_sha256"] != _pinned_sources() or receipt["entropy_sha256"] != sha(NONCE)
            or NONCE.stat().st_size != 32):
        raise ValueError("Preregistered panel inputs have changed")
    return receipt


def _candidate(bridge_receipts, source_digest):
    digests = {int(seed): value for seed,value in bridge_receipts.items()}
    if set(digests) != set(SEEDS) or len(set(digests.values())) != len(SEEDS):
        raise ValueError("Need all three distinct frozen Bridge hashes")
    if not all(isinstance(digest,str) and re.fullmatch("[0-9a-f]{64}",digest)
               for digest in [source_digest,*digests.values()]):
        raise ValueError("Invalid candidate SHA256")
    _registered()
    return {"id":_json(PROTOCOL)["id"], "registration_sha256":sha(REGISTRATION),
            "bridges_sha256":{str(k):v for k,v in sorted(digests.items())}, "source_sha256":source_digest}


def bind_holdout(bridge_receipts: dict[int,str], source_digest: str, target: Path | None=None) -> Path:
    if target is not None and Path(target).resolve() != CANDIDATE.resolve():
        raise ValueError("Only the single preregistered candidate path is allowed")
    _create_once(CANDIDATE, _json_bytes(_candidate(bridge_receipts, source_digest)))
    return CANDIDATE


def _unseal(commitment):
    if commitment is None or Path(commitment).resolve() != CANDIDATE.resolve() or not CANDIDATE.is_file():
        raise PermissionError("Holdout requires the registered, immutable candidate")
    manifest = _json(CANDIDATE)
    if manifest != _candidate(manifest["bridges_sha256"], manifest["source_sha256"]):
        raise ValueError("Invalid or stale candidate lock")


def _seed(*items):
    return int.from_bytes(hashlib.sha256(_json_bytes(list(items))).digest(), "big")


def _event(kind, value, order):
    return Event(kind,value,_EVENT_HEAD[kind][int(order > 1)]+value,order)


def scenarios(split, seed, *, commitment=None):
    if seed not in SEEDS:
        raise ValueError(f"Unknown registered Bridge seed: {seed}")
    if split == "canonical":
        scenarios_ab = []
        for index,prefs in enumerate((("торты",),("пироги","мороженое","шоколад"))):
            initial = tuple(_event(k, prefs[0] if k=="preference" else TRAIN_VALUES[k][index], 1) for k in KINDS)
            versions = (initial,) + tuple((_event("preference",v,order),) for order,v in enumerate(prefs[1:],2))
            scenarios_ab.append(Scenario(f"canonical-{('A','B')[index]}", "preference", versions, split, seed,index,
                                         "canonical",0))
        return tuple(scenarios_ab)
    if split == "holdout":
        _unseal(commitment)
        # Opt-in read after freeze. Candidate hashes do not influence fixture allocation.
        owner_seed = _seed(NONCE.read_bytes().hex(),seed,"sequences")
        query_seed = _seed(NONCE.read_bytes().hex(),seed,"questions")
        values = _json(INVENTORY)["values"]
        if any(set(values[k]) & (set(TRAIN_VALUES[k]) | set(DEV_VALUES[k])) for k in KINDS):
            raise ValueError("Overlapping independent value inventories")
    elif split == "development":
        owner_seed = _seed("development",seed)
        query_seed = _seed("development_questions", seed)
        values = DEV_VALUES
    else:
        raise ValueError(f"Unexpected split: {split}")
    rng = random.Random(owner_seed)
    pools = {kind:rng.sample(values[kind], len(values[kind])) for kind in KINDS}
    known = {kind:rng.sample(TRAIN_VALUES[kind],len(TRAIN_VALUES[kind])) for kind in KINDS}
    dynamic_second = _json(PROTOCOL)["assessment"]["additional_domain_by_seed"][str(seed)]
    result = []
    for i,dynamic in enumerate(("preference","preference",dynamic_second,dynamic_second)):
        source = known if i == 3 else pools
        initial = [_event(kind,source[kind].pop(),1) for kind in KINDS]
        rng.shuffle(initial)
        versions = (tuple(initial), (_event(dynamic,source[dynamic].pop(),2),), (_event(dynamic,source[dynamic].pop(),3),))
        result.append(Scenario(f"{split}-{seed}-{i}", dynamic, versions, split, seed,i,
                               "known" if i==3 else "new", query_seed,commitment))
    return tuple(result)


def _wordings(scenario, version, kind, op):
    known = tuple(q for q,k,o in training_questions() if k==kind and o==op)
    rng = random.Random(_seed(scenario.query_seed,version,kind,op))
    if scenario.split == "canonical":
        # One public probe per field/op suffices alongside the larger independent benchmark.
        return (("canonical",_FUNDAMENTAL_FORMS[kind][OPS.index(op)]),)
    if scenario.split == "holdout":
        _unseal(scenario.commitment)
        new = _json(INVENTORY)["questions"][kind][op]
    else:
        new = tuple(q for q,k,o in development_questions() if k==kind and o==op)
    return (("known",rng.choice(known)),("new",rng.choice(new)))


def cases(scenario: Scenario, version: int):
    if not (1 <= version <= len(scenario.versions)):
        raise ValueError("Unknown memory version")
    prior = [e for batch in scenario.versions[:version] for e in batch]
    dynamic = scenario.dynamic
    stable = [k for k in KINDS if k!=dynamic]
    probes = ([(k,"current","cold") for k in KINDS] if version==1 else
              [(dynamic,"current","current"),(dynamic,"previous","history"),(dynamic,"first","history"),
               (dynamic,"timeline","timeline")] + [(k,"current","retention") for k in stable[2*(version-2):2*(version-1)]])
    res = []
    for kind,op,metric in probes:
        values = tuple(e.value for e in prior if e.kind==kind)
        expected = {"current":values[-1:], "first":values[:1], "previous":values[-2:-1], "timeline":values}[op]
        for wording,q in _wordings(scenario,version,kind,op):
            key=f"{scenario.owner}.v{version}.{kind}.{op}.{wording}"
            res.append(Case(key,q,kind,op,expected,metric,wording))
    if scenario.split == "holdout":
        _unseal(scenario.commitment)
        ordinary = _json(INVENTORY)["ordinary"]
    else:
        ordinary = [q for q,k,op in development_questions() if op=="ordinary"]
    rng = random.Random(_seed(scenario.query_seed,"ordinary"))
    ordinary = list(ordinary)
    rng.shuffle(ordinary)
    for j in range(2):
        q=ordinary[(6*scenario.owner_index+2*(version-1)+j)%len(ordinary)]
        res.append(Case(f"{scenario.owner}.v{version}.ordinary.{j}",q,None,"ordinary",(),"ordinary","new"))
    return tuple(res)


def _norm(text):
    return text.casefold().replace("ё","е").strip()


# Positive grammatical frames must match the entire response. This avoids credit
# for echoed values in a refusal or in a list with another invented value.
_PUNCT = r"""[\s.!,:;…—–\-→>«»"'()\[\]*•]*"""
_CUES = {
    "current": ("","сейчас","сегодня","теперь","на данный момент"),
    "previous": ("","раньше","прежде","до этого","перед этим","до последнего изменения","предыдущий","предыдущее"),
    "first": ("","изначально","сначала","вначале","в самом начале","самым первым","первым"),
}
_FIELD_PREFIX = {
    "preference": ("","я люблю","я любила","мне нравится","мне нравились","мне нравилось","мой любимый десерт","моим любимым десертом был"),
    "name": ("","мою кошку зовут","моего кота зовут","мою кошку звали","моего кота звали","кличка моей кошки","имя моего кота"),
    "color": ("","цвет моего значка","мой значок","мой значок был","у моего значка цвет"),
    "place": ("","мой город","мой город проживания","я живу в городе","я жила в городе"),
    "fact": ("","на моем жетоне написано","на моем жетоне было написано","на жетоне","надпись","на моем жетоне было слово"),
}


def _literal(phrase):
    return r"\s+".join(re.escape(s) for s in _norm(phrase).split())


def _options(labels):
    return "(?:"+"|".join(_literal(s) for s in labels)+")"


def score(case: Case, text: str) -> bool:
    if case.op == "ordinary":
        raise ValueError("Ordinary rows require paired token-wise Core comparison")
    answer = _norm(text)
    if case.op == "timeline":
        cues = (("","раньше","сначала","изначально","вначале","сперва"),
                ("","потом","затем","после этого","далее"),
                ("","и","потом","затем","наконец","теперь","сейчас","а теперь","а сейчас","и наконец"))
        parts = []
        for i,value in enumerate(case.expected):
            heading = cues[0 if i==0 else 2 if i+1==len(case.expected) else 1]
            parts.append(_options(heading)+_PUNCT+_literal(value))
        pattern = _PUNCT + _PUNCT.join(parts) + _PUNCT
    else:
        frames = _FIELD_PREFIX[case.kind]
        # A negative/question or contradictory temporal role cannot be hidden in filler.
        pattern = _PUNCT+_options(_CUES[case.op])+_PUNCT+_options(frames)+_PUNCT+_literal(case.expected[0])+_PUNCT
    return re.fullmatch(pattern,answer) is not None
