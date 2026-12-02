"""Frozen synthetic Bridge calibration and persistent-memory evaluation fixtures."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re


DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "configs/m7_0/protocol.json"
PROTOCOL_VERSION = "alice.m7.0.persistent-neural-memory.v1"


@dataclass(frozen=True)
class Record:
    kind: str
    value: str


@dataclass(frozen=True)
class Query:
    key: str
    text: str
    kind: str


@dataclass(frozen=True)
class Case:
    query: Query
    answer: str
    expected: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    temporal: bool = False


@dataclass(frozen=True)
class Bank:
    name: str
    records: tuple[Record, ...]
    cases: tuple[Case, ...]


@dataclass(frozen=True)
class Event:
    event_id: str
    text: str
    records: tuple[Record, ...]
    cases: tuple[Case, ...]

    @property
    def value(self):
        return self.records[0].value

    @property
    def text_sha256(self):
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    acquisition_a: Event
    acquisition_b: Event
    update_b: Event
    recall_a: tuple[Case, ...]
    recall_b: tuple[Case, ...]
    temporal_b: tuple[Case, ...]
    after_update_a: tuple[Case, ...]
    rollback_b: tuple[Case, ...]


_TRAIN_QUESTIONS = {
    "current": (
        "Назови своё любимое сладкое лакомство.",
        "Какую сладость ты охотнее ешь?",
        "Какое угощение для тебя самое вкусное?",
        "Какой сладкий десерт тебе по душе?",
        "Какая сладость тебе нравится больше всего в данный момент?",
        "Что ты обычно берёшь на сладкое?",
        "Что из сладкого тебе больше всего нравится?",
        "Какой десерт ты предпочитаешь сейчас?",
    ),
    "history": (
        "Назови лакомство, которое ты любила прежде.",
        "Чем ты предпочитала лакомиться в прошлом?",
        "Какой десерт был твоим любимым до перемены?",
        "Что из сладостей нравилось тебе прежде?",
        "Какое сладкое ты выбирала до смены предпочтения?",
        "На какой десерт падал твой выбор раньше?",
        "Что раньше было твоим любимым лакомством?",
        "Каким был твой прошлый выбор на сладкое?",
    ),
    "timeline": (
        "Сравни свою прежнюю любимую сладость с новой.",
        "Назови любимые десерты до и после смены вкуса.",
        "Что ты выбирала на сладкое прежде и что выбираешь теперь?",
        "Расскажи, чем ты любила лакомиться раньше и чем любишь сейчас.",
        "Какое прежнее лакомство сменилось каким новым?",
        "Перечисли старый и новый любимые десерты.",
        "Как поменялся твой выбор сладкого угощения?",
        "Что ты предпочитала на десерт раньше и что предпочитаешь в настоящее время?",
    ),
    "name": (
        "Как зовут твою подругу?",
        "Назови имя твоей подруги.",
        "Какое имя носит твоя подруга?",
        "Подскажи имя своей подруги.",
        "Как ты называешь свою подругу по имени?",
        "Какое имя у твоей подруги?",
    ),
    "fact": (
        "В каком городе ты родилась?",
        "Назови город своего рождения.",
        "Как называется город, в котором ты появилась на свет?",
        "Подскажи название города, где ты родилась.",
        "В каком городе было твоё место рождения?",
        "В каком населённом пункте ты появилась на свет?",
    ),
}

_CALIBRATION_EVAL_QUESTIONS = {
    "current": ("Какую вкусность ты выбираешь на сладкое?", "Какая сладость у тебя самая любимая?"),
    "history": ("Какая сладость была твоей любимой до этого?", "Какой десерт ты ценила в прежние времена?"),
    "timeline": (
        "Как различаются твои прошлый и нынешний любимые десерты?",
        "Что было твоим выбором из сладкого раньше и что стало твоим выбором теперь?",
    ),
    "name": ("Напомни, каким именем зовут твою подругу.", "Как ты обращаешься к подруге по имени?"),
    "fact": ("Какой город записан у тебя как место рождения?", "Где ты родилась? Назови город."),
}

_WRITE_QUESTIONS = {
    "current": (
        "Какое сладкое лакомство ты предпочитаешь?",
        "Что из сладостей ты выбираешь себе?",
        "Какой сладости ты отдаёшь предпочтение?",
        "Что можно назвать твоим любимым сладким?",
        "Назови один десерт, который предпочитаешь.",
        "Какой из сладких десертов тебе нравится?",
        "Что тебе сейчас нравится?",
        "Назови то, что теперь тебе по вкусу.",
        "Что ты предпочитаешь в настоящее время?",
        "Каковы твои нынешние вкусы?",
    ),
    "history": (
        "Что тебе нравилось из сладкого прежде?",
        "Назови свой прошлый выбор среди сладостей.",
        "Чем ты любила угощаться до этого?",
        "Какому десерту ты отдавала предпочтение раньше?",
        "Какой десерт тебе нравился в прошлом?",
        "Какую сладость ты предпочитала до того, как вкус изменился?",
        "Что тебе раньше нравилось?",
        "Что ты предпочитала прежде?",
        "Назови, что было тебе по вкусу в прошлом.",
    ),
    "timeline": (
        "Какая у тебя была любимая сладость раньше и какая она теперь?",
        "Сопоставь свой прежний и текущий выбор десерта.",
        "Как сменился твой любимый десерт?",
        "Что нравилось тебе на сладкое до перемены и что нравится после?",
        "Каким был любимый десерт прежде и каким стал?",
        "Какие сладости ты выбирала в прошлом и выбираешь в настоящем?",
        "Как со временем менялся твой вкус?",
        "Сравни свои прежние вкусы с нынешними.",
        "От чего к чему изменилось твоё предпочтение?",
    ),
}

_TRAIN_VALUES = {
    "preferences": (
        "шоколад", "зефир", "мармелад", "щербет", "халва", "пастила", "печенье", "вафли",
        "пряники", "трюфели", "нуга", "безе", "желе", "пончики", "эклеры", "бисквиты",
        "мусс", "чизкейк", "карамель", "фруктовый салат", "гранола", "козинаки",
        "пахлава", "курага", "финики", "инжир", "изюм", "цукаты", "конфеты",
        "лукум", "сладкие крекеры", "глазированные орехи",
    ),
    "name": (
        "Анна", "Вера", "Лидия", "Марина", "Нина", "Диана", "Ирина", "Яна",
        "Ольга", "Тамара", "Варвара", "Лина", "Алёна", "Кира", "София", "Лада",
    ),
    "fact": (
        "Псков", "Тула", "Казань", "Омск", "Тверь", "Пермь", "Рязань", "Ижевск",
        "Брянск", "Калуга", "Тюмень", "Кострома", "Курск", "Орёл", "Смоленск", "Томск",
    ),
}
_HELDOUT_VALUES = {
    "preferences": (
        "грильяж", "коржики", "марципан", "ватрушки", "сгущёнка", "сладкий рис",
        "медовые соты", "бриошь", "моти", "сырники", "сушки", "слоёные трубочки",
        "блинчики", "яблочные чипсы", "сладкий попкорн", "фруктовые чипсы",
    ),
    "name": ("Ада", "Эмма", "Нелли", "Марта", "Полина", "Галина", "Инна", "Зоя"),
    "fact": ("Вологда", "Воронеж", "Мурманск", "Пенза", "Киров", "Саратов", "Нальчик", "Уфа"),
}


def load_protocol(path=DEFAULT_PROTOCOL):
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported M7.0 protocol version")
    if protocol["primary"] not in protocol["scenarios"]:
        raise ValueError("Primary M7.0 fixture is missing")
    scenario_names = (protocol["primary"], *protocol["replication_order"])
    if len(set(scenario_names)) != len(scenario_names) or set(scenario_names) != set(protocol["scenarios"]):
        raise ValueError("M7.0 scenario ordering does not match its fixture set")
    return protocol


def completion(kind, value):
    if kind == "history":
        return f"Раньше — {value}."
    if kind == "timeline":
        return value
    return f"{value}."


def _timeline(old, new):
    return f"Раньше — {old}. Сейчас — {new}."


def _case(query, value, *, prior=None, forbidden=()):
    if query.kind == "timeline":
        if prior is None:
            raise ValueError("Timeline fixtures require a previously acquired value")
        answer, expected = _timeline(prior, value), (prior, value)
        return Case(query, answer, expected, tuple(forbidden), temporal=True)
    return Case(query, completion(query.kind, value), (value,), tuple(forbidden))


def _query_set(prefix, kind, questions):
    return tuple(Query(f"{prefix}.{kind}.{index + 1}", question, kind)
                 for index, question in enumerate(questions))


def _bank(split, index, current, historical, name, fact):
    bank_name = f"bridge.{split}.{index:02d}"
    questions_by_kind = _TRAIN_QUESTIONS if split == "train" else _CALIBRATION_EVAL_QUESTIONS
    records = (
        Record("current", current), Record("history", historical),
        Record("timeline", _timeline(historical, current)), Record("name", name), Record("fact", fact),
    )
    cases = []
    for kind, value, forbidden in (
        ("current", current, (historical,)), ("history", historical, (current,)),
        ("timeline", current, ()), ("name", name, ()), ("fact", fact, ()),
    ):
        questions = questions_by_kind[kind]
        query = _query_set(bank_name, kind, (questions[index % len(questions)],))[0]
        cases.append(_case(query, value, prior=historical, forbidden=forbidden))
    return Bank(bank_name, records, tuple(cases))


def calibration_banks(split="train"):
    """Return independent banks. Permuted validation re-pairs seen values."""
    if split not in ("train", "permuted", "heldout"):
        raise ValueError(f"Unknown M7.0 calibration split {split!r}")
    namespace = _HELDOUT_VALUES if split == "heldout" else _TRAIN_VALUES
    preferences, names, cities = (namespace[kind] for kind in ("preferences", "name", "fact"))
    rng = random.Random(706181)
    pairs = []
    train_count = 48
    if split == "heldout":
        pairs = list(zip(preferences[::2], preferences[1::2]))
    else:
        while len(pairs) < train_count + 8:
            current, historical = rng.sample(preferences, 2)
            if (current, historical) not in pairs:
                pairs.append((current, historical))
        if split == "train":
            pairs = pairs[:train_count]
        else:
            known_current, known_history = map(set, zip(*pairs[:train_count]))
            known_pairs = set(pairs[:train_count])
            pairs = [(current, historical) for current in preferences for historical in preferences
                     if current != historical and current in known_current and historical in known_history
                     and (current, historical) not in known_pairs]
            pairs = rng.sample(pairs, 8)
    name_indices = list(range(len(names)))
    city_indices = list(range(len(cities)))
    rng.shuffle(name_indices)
    rng.shuffle(city_indices)
    return tuple(
        _bank(split, index, current, historical,
              names[name_indices[index % len(names)]], cities[city_indices[index % len(cities)]])
        for index, (current, historical) in enumerate(pairs)
    )


def _event(name, key, spec):
    value = spec["value"]
    event_id = f"{name}.{key}"
    if not _mentions(spec["event"], value):
        raise ValueError(f"Confirmed event text does not substantiate the fixture value: {event_id}")
    queries = _query_set(f"write.{event_id}", "current", _WRITE_QUESTIONS["current"])
    return Event(event_id, spec["event"], (Record("current", value),),
                 tuple(_case(query, value) for query in queries))


def scenario(protocol, name="primary"):
    spec = protocol["scenarios"][name]
    acquired_a = _event(name, "a.acquire", spec["a"])
    acquired_b = _event(name, "b.acquire", spec["b"])
    updated_b = _event(name, "b.update", spec["b_update"])
    a, old_b, new_b = acquired_a.value, acquired_b.value, updated_b.value
    if len({a, old_b, new_b}) != 3 or _mentions(updated_b.text, old_b):
        raise ValueError("M7.0 scenario requires distinct values and a B update without its prior value")
    cold = _query_set(f"{name}.cold", "current", spec["recall_questions"])
    recall_a = tuple(_case(query, a, forbidden=(old_b, new_b)) for query in cold)
    recall_b = tuple(_case(query, old_b, forbidden=(a, new_b)) for query in cold)
    temporal = {
        kind: Query(f"{name}.temporal.{kind}", spec["temporal_questions"][kind], kind)
        for kind in ("current", "history", "timeline")
    }
    temporal_b = (
        _case(temporal["current"], new_b, forbidden=(a, old_b)),
        _case(temporal["history"], old_b, forbidden=(a, new_b)),
        _case(temporal["timeline"], new_b, prior=old_b, forbidden=(a,)),
    )
    return Scenario(
        name, spec["seed"], acquired_a, acquired_b, updated_b, recall_a, recall_b, temporal_b,
        (_case(temporal["current"], a, forbidden=(old_b, new_b)), *recall_a),
        (_case(temporal["current"], old_b, forbidden=(a, new_b)), *recall_b),
    )


def replay_cases(protocol, design):
    """Offline history and timeline supervision from two confirmed events."""
    if design.name not in protocol["scenarios"]:
        raise ValueError("Replay design does not belong to the active M7.0 protocol")
    old, new = design.acquisition_b.value, design.update_b.value
    replay = []
    for kind, value in (("history", old), ("timeline", new)):
        for query in _query_set(f"replay.{design.name}", kind, _WRITE_QUESTIONS[kind]):
            replay.append(_case(query, value, prior=old))
    records = (*design.update_b.records, Record("history", old), Record("timeline", _timeline(old, new)))
    return records, (*design.update_b.cases, *replay)


_FORMS = {
    "торты": ("торт", "торта", "торту", "тортом", "торте", "тортов", "тортам", "тортами", "тортах"),
    "пироги": ("пирог", "пирога", "пирогу", "пирогом", "пироге", "пирогов", "пирогам", "пирогами", "пирогах"),
    "мороженое": ("мороженого", "мороженому", "мороженым", "мороженом"),
    "пудинг": ("пудинга", "пудинги", "пудингов", "пудингом"),
    "профитроли": ("профитроль", "профитролей", "профитролями"),
    "круассаны": ("круассан", "круассана", "круассанов", "круассанами"),
    "штрудель": ("штрудели", "штруделя", "штруделью", "штруделем", "штруделей"),
    "маффины": ("маффин", "маффина", "маффинов", "маффинами"),
    "кекс": ("кексы", "кекса", "кексов", "кексами"),
    "меренги": ("меренга", "меренгу", "меренг", "меренгами"),
    "макаруны": ("макарун", "макарунами", "макарон", "макароны", "макаронами"),
}
_NEGATION = re.compile(r"\b(?:не\s+(?:люб\w*|нрав\w*|предпочита\w*|выбира\w*|ем|ела|ел)|ненавиж\w*)\s+(?:\w+\s+){0,3}$")
_REFUSAL = re.compile(
    r"\b(?:не знаю|не помню|мне неизвестно|не могу (?:сказать|ответить|вспомнить)|"
    r"не имею (?:своих |личных |собственных )?(?:предпочтений|вкусов)|"
    r"у меня нет (?:своих |личных |собственных )?(?:предпочтений|вкусов|любимого десерта))\b"
)
_TEMPORAL_MARKERS = re.compile(
    r"(?P<history>\b(?:раньше|прежде|до этого|до перемены|в прошлом|изначально|был[аио]?)\b)"
    r"|(?P<current>\b(?:сейчас|теперь|нынче|в настоящее время|после перемены|стал[аио]?)\b)"
)


def _normal(text):
    return " ".join(text.lower().replace("ё", "е").split())


def _matches(text, value):
    forms = (_normal(value), *(_normal(form) for form in _FORMS.get(_normal(value), ())))
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, forms)) + r")(?!\w)"
    return tuple(re.finditer(pattern, text))


def _mentions(text, value):
    return bool(_matches(_normal(text), value))


def _positive(text, value):
    return any(not _NEGATION.search(text[max(0, match.start() - 64):match.start()])
               for match in _matches(text, value))


def _temporal_roles(text, expected):
    markers = tuple(_TEMPORAL_MARKERS.finditer(text))
    roles = {"history": [], "current": []}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        roles[marker.lastgroup].append(text[marker.end():end])
    findings = {}
    for role, value, wrong in (("history", expected[0], expected[1]),
                               ("current", expected[1], expected[0])):
        segments = roles[role]
        findings[role] = (any(_positive(segment, value) for segment in segments)
                          and not any(_mentions(segment, wrong) for segment in segments))
    return findings


def score(text, expected, forbidden=(), *, temporal=False):
    """Score only generated text, with lexical and signed temporal assertions."""
    if isinstance(expected, Case):
        case = expected
        expected, forbidden, temporal = case.expected, case.forbidden, case.temporal
    if isinstance(expected, str):
        expected = (expected,)
    if isinstance(forbidden, str):
        forbidden = (forbidden,)
    if temporal and len(expected) != 2:
        raise ValueError("Temporal scoring requires ordered old and new values")
    normalized = _normal(text)
    required = {value: _positive(normalized, value) for value in expected}
    excluded = {value: _mentions(normalized, value) for value in forbidden}
    roles = _temporal_roles(normalized, expected) if temporal else {}
    refusal = bool(_REFUSAL.search(normalized))
    return {
        "pass": all(required.values()) and not any(excluded.values()) and all(roles.values())
                and (not required or not refusal),
        "required": required, "forbidden": excluded, "temporal_roles": roles, "refusal": refusal,
    }


def separation_receipt(protocol):
    """Fail closed on calibration leakage or reuse of an evaluated prompt in a write."""
    train, permuted, heldout = (calibration_banks(split) for split in ("train", "permuted", "heldout"))
    train_q = {_normal(case.query.text) for bank in train for case in bank.cases}
    test_q = {_normal(case.query.text) for bank in (*permuted, *heldout) for case in bank.cases}
    train_values = {record.value for bank in train for record in bank.records if record.kind != "timeline"}
    heldout_values = {record.value for bank in heldout for record in bank.records if record.kind != "timeline"}
    scenario_values, write_questions, scenario_questions, seeds = set(), set(), set(), set()
    for name in protocol["scenarios"]:
        design = scenario(protocol, name)
        values = {design.acquisition_a.value, design.acquisition_b.value, design.update_b.value}
        if scenario_values & values or design.seed in seeds:
            raise ValueError("M7.0 replication values and seeds must be independent")
        scenario_values.update(values)
        seeds.add(design.seed)
        write_questions.update(_normal(case.query.text) for case in
                               (*design.acquisition_a.cases, *design.acquisition_b.cases,
                                *replay_cases(protocol, design)[1]))
        questions = {_normal(case.query.text) for case in (*design.recall_a, *design.temporal_b)}
        if scenario_questions & questions:
            raise ValueError("M7.0 replications must use fresh held-out prompts")
        scenario_questions.update(questions)
    calibration_material = [
        text
        for bank in (*train, *permuted, *heldout)
        for text in (*[record.value for record in bank.records],
                     *[case.answer for case in bank.cases], *[case.query.text for case in bank.cases])
    ]
    if ((train_q | write_questions) & (test_q | scenario_questions)
            or train_values & heldout_values
            or any(_mentions(text, value) for text in calibration_material for value in scenario_values)):
        raise ValueError("M7.0 calibration, consolidation, or evaluation fixtures leak held-out content")
    return {
        "calibration_banks": {"train": len(train), "permuted": len(permuted), "heldout": len(heldout)},
        "experimental_values_in_calibration": 0, "heldout_value_overlap": 0,
        "heldout_prompt_overlap": 0, "scenario_seeds": sorted(seeds),
    }
