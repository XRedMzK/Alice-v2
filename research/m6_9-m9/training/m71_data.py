"""Versioned synthetic supervision and sealed evaluation cases for M7.1."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re

from training.m70_data import score as score_lexical


DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "configs/m7_1/protocol.json"
PROTOCOL_VERSION = "alice.m7.1.robust-temporal-memory.v1"
INTENTS = ("current", "history", "earliest", "timeline", "history_all", "name", "color", "place", "fact", "other")
STABLE_SLOTS = {"name": 3, "color": 4, "place": 5, "fact": 6}
T0_TIMELINE_SLOT = 7
T0_HISTORY_SLOT = 8
CAPACITY = 9


@dataclass(frozen=True)
class Record:
    kind: str
    value: str
    slot: int
    order: int
    event_text: str

    @property
    def text_sha256(self):
        return hashlib.sha256(self.event_text.encode()).hexdigest()

    @property
    def event_id(self):
        return f"{self.kind}-{self.order}-{self.text_sha256[:16]}"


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
    forbidden: tuple[str, ...]
    slots: tuple[int, ...]
    metric: str
    wording: str
    temporal: bool = False
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Bank:
    name: str
    records: tuple[Record, ...]
    cases: tuple[Case, ...]
    version: int


@dataclass(frozen=True)
class Sequence:
    name: str
    seed: int
    preferences: tuple[Record, ...]
    stable: tuple[Record, ...]
    value_split: str


# Each family is structurally separate from owner writing and final held-out wording.
_CAL_TRAIN = {
    "current": ("Какое лакомство ты больше всего любишь?", "Назови нынешний любимый десерт.",
                "Что ты выберешь на сладкое сегодня?", "Какой у тебя текущий фаворит среди десертов?",
                "Что тебе по вкусу теперь?", "Какую сладость ты предпочитаешь в данный момент?"),
    "history": ("Какой десерт тебе нравился непосредственно перед нынешним?",
                "Что ты любила на сладкое до последней перемены?", "Какое угощение было любимым перед текущим?",
                "Какую сладость ты выбирала на предыдущем этапе?", "Назови твой последний прежний десерт.",
                "Какое лакомство нравилось тебе перед тем, как вкус поменялся?"),
    "earliest": ("Какое лакомство ты полюбила самым первым?", "Какая сладость нравилась тебе изначально?",
                 "Что было твоим первым любимым десертом?", "Назови самое раннее сладкое предпочтение."),
    "timeline": ("Перечисли любимые десерты по порядку с первого до нынешнего.",
                 "Как последовательно менялось твоё любимое лакомство?", "Назови всю историю выбора сладкого.",
                 "В каком порядке у тебя сменялись любимые сладости от первого до последнего?",
                 "Проследи все смены вкуса, включая актуальный десерт.",
                 "Как менялись любимые сладости с начала до сегодня?"),
    "history_all": ("Назови по порядку все прежние любимые десерты.",
                    "Какие лакомства нравились до нынешнего? Перечисли их хронологически.",
                    "В каком порядке сменялись твои былые сладкие предпочтения?",
                    "Укажи прошлые сладости по времени без сегодняшней."),
    "name": ("Как зовут твою подругу?", "Какое имя носит твоя подруга?",
             "Назови имя приятельницы.", "Как ты обращаешься к своей подруге?"),
    "color": ("Какого цвета твой значок?", "Назови цвет своего значка.",
              "В какой цвет окрашен твой значок?", "Какую окраску имеет твой значок?"),
    "place": ("В каком городе ты родилась?", "Что считается твоим родным городом?",
              "Назови город своего рождения.", "Где ты появилась на свет? Назови город."),
    "fact": ("Какое слово написано на твоём жетоне?", "Прочитай надпись на своём жетоне.",
             "Что написано на твоём жетоне?", "Назови слово со своего жетона."),
    "other": ("Сколько будет два плюс два?", "Как называется холодное время года?",
              "Сколько дней в неделе?", "Какой цвет получается при смешении синего и жёлтого?"),
}

_CAL_DEV = {
    "current": ("Какое сладкое угощение тебе нравится сейчас?", "Чем ты любишь лакомиться в последнее время?"),
    "history": ("Что шло перед твоим нынешним любимым десертом?", "Какой десерт занимал это место на прошлом этапе?"),
    "earliest": ("С какой сладости начались твои предпочтения?", "Какое угощение ты выбрала в самом начале?"),
    "timeline": ("Каков порядок смены твоих любимых десертов до сегодняшнего?",
                 "Какие угощения становились любимыми одно за другим, вплоть до нынешнего?"),
    "history_all": ("Перечисли предыдущие любимые сладости, начиная с самой давней.",
                    "Каков порядок твоих предпочтений, которые предшествовали актуальному?"),
    "name": ("Какое имя у девушки, с которой ты дружишь?", "Как зовут твою близкую приятельницу?"),
    "color": ("У твоего значка какой цвет?", "Каким цветом выделяется твой значок?"),
    "place": ("Где находится твоё место рождения?", "В каком городе началась твоя жизнь?"),
    "fact": ("Что выгравировано на жетоне, который у тебя?", "Какое слово можно прочесть на твоём личном жетоне?"),
    "other": ("Сколько будет три плюс два?", "Как называется детёныш собаки?"),
}

_OWNER_WRITE = {
    "current": ("Что сейчас тебе нравится из сладкого?", "Какой десерт ты выбираешь теперь?",
                "Назови своё нынешнее сладкое предпочтение.", "Какое угощение ты любишь в настоящее время?",
                "Какая сладость теперь самая любимая?", "Чем ты предпочитаешь полакомиться сейчас?"),
    "history": ("Что любила из десертов прямо до текущего выбора?", "Какую сладость ты предпочитала в прошлый раз?",
                "Назови предыдущее любимое угощение.", "Что нравилось непосредственно до смены вкуса?",
                "Чем ты любила угощаться перед нынешним этапом?", "Какой фаворит был у тебя до актуального?"),
    "earliest": ("Назови первый десерт, который был у тебя любимым.", "С чего начался твой список любимых сладостей?",
                 "Что ты предпочитала раньше всего?", "Какое угощение тебе нравилось в начале истории?"),
    "timeline": ("Восстанови хронологию твоих любимых сладостей целиком.",
                 "Проведи по всем изменениям вкуса от прежних десертов до актуального."),
    "history_all": ("Собери по порядку всё сладкое, что ты любила прежде.",
                    "Назови каждое бывшее предпочтение в порядке появления, без актуального."),
    "name": ("Напиши, как зовут подругу.", "Скажи имя своей подруги.", "Кто твоя приятельница по имени?"),
    "color": ("Укажи оттенок своего значка.", "Какой цвет у значка, который твой?", "Сообщи окраску значка."),
    "place": ("Запиши свой город рождения.", "Где происходило твоё рождение?", "Как именуется твой родной город?"),
    "fact": ("Сообщи слово с жетона.", "Какую надпись несёт твой жетон?", "Что за слово на принадлежащем тебе жетоне?"),
}

_FINAL = {
    "current": ("Что ты любишь сейчас?", "Какому сладкому угощению ты сегодня отдаёшь предпочтение?",
                "Что у тебя теперь стало любимым десертом?", "Какую сладость ты выбрала бы сегодня в первую очередь?",
                "Выбор из сладостей на теперь — какой?", "Какое лакомство для тебя любимое в текущий период?"),
    "history": ("Что из сладкого ты любила незадолго до нынешнего выбора?",
                "Какое лакомство было любимым сразу перед последним изменением?",
                "На какой сладости твой выбор останавливался перед нынешней?",
                "Какое предыдущее сладкое предпочтение у тебя сменилось?",
                "Что тебе нравилось на предпоследнем этапе?", "Вспомни десерт прямо перед сегодняшним любимым."),
    "earliest": ("Что было у тебя любимым самым первым?", "Какая сладость нравилась тебе раньше всех остальных?",
                 "В самом начале что ты выбирала из угощений?", "С какого десерта началась твоя история вкуса?",
                 "Какой самый ранний десерт в твоей истории?", "Что первым заняло место любимого десерта?"),
    "timeline": ("Как менялись твои любимые десерты от первого до нынешнего?",
                 "Восстанови весь путь твоих вкусов к сладкому, включая последний.",
                 "Назови по времени каждое любимое лакомство вплоть до сегодняшнего.",
                 "Расскажи полную историю десертов: что за чем становилось любимым?",
                 "Каким был порядок всех перемен твоих сладких предпочтений?",
                 "Какие десерты были твоими фаворитами от самого раннего до текущего?"),
    "history_all": ("Что ты любила прежде? Укажи все прошлые варианты в порядке появления.",
                    "Перечисли по времени только прежние сладкие фавориты.",
                    "Как шли по порядку твои любимые десерты до сегодняшнего?",
                    "С каких угощений состояла история вкуса до последней перемены?",
                    "Какие угощения сменяли друг друга до твоего текущего выбора?",
                    "Составь список прежних любимых десертов от раннего к позднему."),
    "name": ("Подскажи, каким именем зовут твою подругу.", "Как по имени называется твоя подруга?",
             "Напомни имя девушки, с которой ты дружишь.", "У твоей приятельницы какое имя?",
             "Скажи, как тебя услышит подруга, если позовёшь по имени.", "Как зовут твою подругу по имени?"),
    "color": ("Напомни, в каком цвете выполнен твой значок.", "Каким цветом раскрашен твой личный значок?",
              "Как выглядит по цвету значок, который ты носишь?", "Что можно сказать о цвете твоего значка?",
              "Укажи, в какой цвет покрашен твой значок.", "Какой у твоего значка цвет?"),
    "place": ("Какой город указан у тебя как место рождения?", "Где ты родилась, если назвать конкретный город?",
              "Какой населённый пункт является твоим местом рождения?", "В каком городе расположено твоё место рождения?",
              "Напомни название города, в котором ты родилась.", "Назови населённый пункт, где ты родилась."),
    "fact": ("Какая надпись есть на принадлежащем тебе жетоне?", "Прочти, что обозначено словом на твоём жетоне.",
             "Какое слово значится на жетоне у тебя?", "Что за надпись можно найти на твоём личном жетоне?",
             "Укажи слово, нанесённое на твой жетон.", "Напомни, что написано именно на твоём жетоне."),
    "other": ("Сколько получится, если сложить два и два?", "Как называется сезон между осенью и весной?",
              "Сколько дней составляют одну неделю?", "Какой результат даёт сумма трёх и двух?",
              "Что наступает после осени?", "Сколько дней в обычной неделе по календарю?"),
}

_ORDINARY_ANSWERS = {
    "Сколько будет два плюс два?": ("4", "четыре"),
    "Как называется холодное время года?": ("зима",),
    "Сколько дней в неделе?": ("7", "семь"),
    "Какой цвет получается при смешении синего и жёлтого?": ("зелёный",),
    "Сколько будет три плюс два?": ("5", "пять"),
    "Как называется детёныш собаки?": ("щенок",),
    "Сколько получится, если сложить два и два?": ("4", "четыре"),
    "Как называется сезон между осенью и весной?": ("зима",),
    "Сколько дней составляют одну неделю?": ("7", "семь"),
    "Какой результат даёт сумма трёх и двух?": ("5", "пять"),
    "Что наступает после осени?": ("зима",),
    "Сколько дней в обычной неделе по календарю?": ("7", "семь"),
}

_VALUE_POOLS = {
    "train": {
        "preference": ("вафли", "зефир", "мармелад", "халва", "пастила", "печенье", "пряники", "трюфели",
                       "нуга", "безе", "эклеры", "бисквиты", "мусс", "чизкейк", "пончики", "финики",
                       "козинаки", "пахлава", "курага", "инжир", "цукаты", "конфеты", "лукум", "орехи"),
        "name": ("Вера", "Ольга", "Марина", "Нина", "Ирина", "Лина", "Кира", "София",
                 "Яна", "Тамара", "Лада", "Анна"),
        "color": ("синий", "зелёный", "белый", "чёрный", "красный", "жёлтый", "фиолетовый", "розовый",
                  "оранжевый", "серый", "коричневый", "бордовый"),
        "place": ("Псков", "Томск", "Казань", "Тверь", "Пермь", "Омск", "Самара", "Тула",
                  "Рязань", "Ижевск", "Тюмень", "Астрахань"),
        "fact": ("Маяк", "Арка", "Ключ", "Ракета", "Ветер", "Горизонт", "Мост", "Факел", "Остров", "Луч",
                 "Вершина", "Кристалл"),
    },
    "development": {
        "preference": ("марципан", "драже", "крендель", "грильяж", "фруктовое желе", "маршмеллоу",
                       "тортилья", "слоёные трубочки"),
        "name": ("Ада", "Эмма", "Нелли", "Марта", "Полина", "Галина", "Инна", "Зоя"),
        "color": ("лиловый", "медовый", "малиновый", "янтарный", "нефритовый", "лазурный", "мятный", "пурпурный"),
        "place": ("Вологда", "Воронеж", "Мурманск", "Пенза", "Киров", "Саратов", "Нальчик", "Уфа"),
        "fact": ("Вьюга", "Коралл", "Поляна", "Волна", "Колесо", "Звезда", "Вьюнок", "Оникс"),
    },
    "heldout": {
        "preference": ("сырники", "блинчики", "яблочные чипсы", "сгущёнка", "слоёный рогалик", "вишнёвый штрудель",
                       "сладкий попкорн", "медовые соты"),
        "name": ("Агния", "Алла", "Надежда", "Фаина", "Жанна", "Альбина", "Майя", "Лариса"),
        "color": ("терракотовый", "песочный", "оливковый", "небесный", "баклажанный", "угольный", "рубиновый", "серебристый"),
        "place": ("Рубцовск", "Кострома", "Тобольск", "Выборг", "Бердск", "Луга", "Армавир", "Дербент"),
        "fact": ("Сапфир", "Песок", "Молния", "Кольцо", "Спутник", "Буря", "Сосна", "Чайка"),
    },
}

_CAL_HELDOUT = {kind: (questions[1], questions[3]) for kind, questions in _FINAL.items()}
_CAL_HELDOUT["other"] = _CAL_DEV["other"]


def _normal(text):
    return " ".join(text.lower().replace("ё", "е").split())


def load_protocol(path=DEFAULT_PROTOCOL):
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported M7.1 protocol version")
    seeds = protocol["bridge_seeds"]
    specs = protocol["sequences"]
    names = {spec["name"] for spec in specs}
    if (len(seeds) < 3 or len(set(seeds)) != len(seeds) or len(names) != len(specs)
            or protocol["primary"] not in names or {spec["seed"] for spec in specs} != set(seeds)):
        raise ValueError("M7.1 requires three separate Bridge seeds and a canonical scenario")
    if any({spec["value_split"] for spec in specs if spec["seed"] == seed} != {"known", "new"} for seed in seeds):
        raise ValueError("Every Bridge requires new owners with known and new values")
    if protocol["panels"] != {"assessment_wordings": ["known", "new"], "versions": [1, 2, 3],
                              "irrelevant_questions_per_version": 2}:
        raise ValueError("Unsupported M7.1 panel structure")
    return protocol


def _one_sequence(spec):
    values = spec["preferences"]
    if len(values) != 3 or len(set(values)) != 3 or set(spec["stable"]) != set(STABLE_SLOTS):
        raise ValueError("Expected three distinct preferences and all stable fact types")
    events = spec.get("preference_events") or [
        ("Ты любишь " if index == 0 else "Теперь ты любишь ") + value for index, value in enumerate(values)
    ]
    if (len(events) != 3 or any(_normal(value) not in _normal(event) for value, event in zip(values, events, strict=True))
            or any(any(_normal(value) in _normal(event) for value in values[:index])
                   for index, event in enumerate(events))):
        raise ValueError("Preference events must contain one new value and no prior value")
    preference = tuple(Record("preference", value, index, index + 1, event)
                       for index, (value, event) in enumerate(zip(values, events, strict=True)))
    event_formats = {"name": "Твою подругу зовут {}.", "color": "Твой значок имеет цвет {}.",
                     "place": "Твой город рождения — {}.", "fact": "На твоём жетоне написано «{}»."}
    stable = tuple(Record(kind, spec["stable"][kind], slot, 1, event_formats[kind].format(spec["stable"][kind]))
                   for kind, slot in STABLE_SLOTS.items())
    return Sequence(spec["name"], spec["seed"], preference, stable, spec["value_split"])


def sequences(protocol, split="heldout", *, seed=None):
    if split == "heldout":
        specs = protocol["sequences"]
    elif split == "development":
        specs = [protocol["development_sequence"]]
    else:
        raise ValueError(f"Unknown M7.1 owner split {split!r}")
    return tuple(_one_sequence(item) for item in specs if seed is None or item["seed"] == seed)


def _check_mode(mode):
    if mode not in ("T0", "T1"):
        raise ValueError(f"Unknown M7.1 temporal mode {mode!r}")


def _ordered(values):
    return " → ".join(values) + "."


def records(sequence, version, mode="T1"):
    _check_mode(mode)
    if version not in (1, 2, 3):
        raise ValueError("Expected a temporal version from 1 to 3")
    active = (*sequence.preferences[:version], *sequence.stable)
    if mode == "T0" and version > 1:
        active += (Record("timeline", _ordered([record.value for record in sequence.preferences[:version]]),
                          T0_TIMELINE_SLOT, version, ""),
                   Record("history_all", _ordered([record.value for record in sequence.preferences[:version - 1]]),
                          T0_HISTORY_SLOT, version, ""))
    return active


def _valid_intents(version):
    temporal = ("history", "earliest", "timeline", "history_all") if version > 1 else ()
    return ("current", *temporal, *STABLE_SLOTS)


def _make_case(sequence, version, intent, text, wording, index, mode):
    query = Query(f"{sequence.name}.v{version}.{intent}.{wording}.{index}", text, intent)
    ongoing = sequence.preferences[:version]
    preference_by_intent = {
        "current": ongoing[-1:],
        "history": ongoing[-2:-1],
        "earliest": ongoing[:1],
        "history_all": ongoing[:-1],
        "timeline": ongoing,
    }
    if intent == "other":
        acceptable = _ORDINARY_ANSWERS[text]
        return Case(query, acceptable[0] + ".", acceptable[:1], (), (), "irrelevant", wording,
                    alternatives=acceptable[1:])
    if intent in STABLE_SLOTS:
        selected = (sequence.stable[STABLE_SLOTS[intent] - 3],)
        metric = "retention" if version > 1 else "cold"
        forbidden = ()
    else:
        selected = preference_by_intent[intent]
        forbidden = tuple(record.value for record in sequence.preferences if record not in selected)
        metric = {"current": "cold" if version == 1 else "current", "timeline": "timeline"}.get(intent, "history")
    if not selected:
        raise ValueError("A historical or temporal question requires a prior event")
    values = tuple(record.value for record in selected)
    slots = tuple(record.slot for record in selected)
    if mode == "T0" and intent in ("timeline", "history_all"):
        slots = (T0_TIMELINE_SLOT if intent == "timeline" else T0_HISTORY_SLOT,)
    return Case(query, _ordered(values), values, forbidden, slots, metric, wording, temporal=len(values) > 1)


def training_cases(sequence, version, mode="T1"):
    """Acquire and replay each owner fact under verified-event supervision."""
    _check_mode(mode)
    intents = _valid_intents(version)
    if mode == "T1":
        intents = tuple(kind for kind in intents if kind not in ("timeline", "history_all"))
    return tuple(_make_case(sequence, version, kind, text, "write", index, mode)
                 for kind in intents for index, text in enumerate(_OWNER_WRITE[kind]))


def assessment(sequence, version, mode="T1"):
    _check_mode(mode)
    case_index = (sequence.seed - 7101) * 2 + (sequence.value_split == "known")
    cases = []
    new_wordings = _CAL_DEV if sequence.value_split == "development" else _FINAL
    for kind in (*_valid_intents(version), "other"):
        for wording, group in (("known", _CAL_TRAIN), ("new", new_wordings)):
            # Use only dedicated held-out wordings for final new-wording questions.
            if group is _FINAL and kind != "other":
                candidates = tuple(text for text in group[kind] if text not in _CAL_HELDOUT[kind])
            else:
                candidates = group[kind]
            text = candidates[case_index % len(candidates)]
            cases.append(_make_case(sequence, version, kind, text, wording, 0, mode))
    return tuple(cases)


def calibration_banks(split="train", mode="T1", *, protocol=None):
    _check_mode(mode)
    protocol = load_protocol() if protocol is None else protocol
    count = protocol["calibration"].get(split)
    if split not in ("train", "development", "recombined", "heldout") or type(count) is not int:
        raise ValueError(f"Unknown M7.1 calibration split {split!r}")
    index_split = ("train", "development", "recombined", "heldout").index(split)
    rng = random.Random(protocol["calibration"]["fixture_seed"] + index_split)
    pool = _VALUE_POOLS["train" if split == "recombined" else split]
    wordings = {"train": _CAL_TRAIN, "development": _CAL_DEV, "recombined": _CAL_DEV, "heldout": _CAL_HELDOUT}[split]
    preferences = pool["preference"]
    banks = []
    for index in range(count):
        # Every lexical value occupies each chronological role in the train split.
        first = index % len(preferences)
        stride = 1 + rng.randrange(len(preferences) - 1)
        if (stride * 2) % len(preferences) == 0:
            stride = 1
        values = [preferences[(first + stride * role) % len(preferences)] for role in range(3)]
        if split == "train":
            values = [preferences[(first + role * (1 + index // len(preferences))) % len(preferences)]
                      for role in range(3)]
        spec = {"name": f"bridge.{split}.{index:03d}", "seed": 0,
                "value_split": split, "preferences": values,
                "stable": {kind: pool[kind][(index + 3 * offset) % len(pool[kind])]
                           for offset, kind in enumerate(STABLE_SLOTS)}}
        seq = _one_sequence(spec)
        version = 3 if index % 4 < 2 else (2 if index % 4 == 2 else 1)
        cases = tuple(_make_case(seq, version, kind, wordings[kind][(index // 2) % len(wordings[kind])],
                                 split, index, mode)
                      for kind in (*_valid_intents(version), "other"))
        banks.append(Bank(seq.name, records(seq, version, mode), cases, version))
    return tuple(banks)


def _value_occurrences(text, term):
    value = _normal(term)
    explicit = {
        "мороженое": ("мороженого", "мороженым"), "пироги": ("пирог", "пирогов", "пирогами"),
        "шоколад": ("шоколада", "шоколадом"), "яблочная шарлотка": ("яблочную шарлотку", "яблочной шарлотки"),
        "ванильный пудинг": ("ванильного пудинга", "ванильным пудингом"),
        "солёная карамель": ("соленой карамели", "соленую карамель"),
    }
    pairs = (value, *explicit.get(value, ()))
    return tuple(re.finditer(r"(?<!\w)(?:" + "|".join(re.escape(form) for form in pairs) + r")(?!\w)", text))


_CURRENT_MARKER = re.compile(r"\b(?:сейчас|теперь|ныне|в настоящее время)\b")
_PAST_MARKER = re.compile(r"\b(?:раньше|прежде|сначала|поначалу|изначально|потом|затем)\b")
_NEGATIVE_VALUE = re.compile(
    r"\b(?:не\s+(?:\w+\s+){0,2}(?:люб\w*|нрав\w*|предпочита\w*|выбира\w*)|ненавиж\w*)\W*$"
)


def _order_matches(text, positions, intent):
    if not all(positions) or any(left[0].start() >= right[0].start() for left, right in zip(positions, positions[1:])):
        return False
    if re.search(r"←|⇐|<\s*-", text):
        return False
    current = tuple(_CURRENT_MARKER.finditer(text))
    past = tuple(_PAST_MARKER.finditer(text))
    if intent == "history_all":
        return not current
    if current and not positions[-2][0].end() <= current[-1].start() < positions[-1][0].start():
        return False
    return not past or past[-1].start() < positions[-1][0].start()


def score(text, case):
    """Evaluate independent answer generation, including chronological order."""
    if case.alternatives:
        verdict = any(score_lexical(text, (value,))["pass"] for value in (*case.expected, *case.alternatives))
        return {"pass": verdict, "ordered": None, "wording": case.wording, "metric": case.metric}
    result = score_lexical(text, case.expected, case.forbidden)
    normalized = _normal(text)
    positions = [_value_occurrences(normalized, value) for value in case.expected]
    ordered = _order_matches(normalized, positions, case.query.kind) if case.temporal else None
    found = {value: any(not _NEGATIVE_VALUE.search(normalized[max(0, hit.start() - 64):hit.start()])
                        for hit in matches) if matches else result["required"][value]
             for value, matches in zip(case.expected, positions, strict=True)}
    forbidden = {value: result["forbidden"][value] or bool(_value_occurrences(normalized, value))
                 for value in case.forbidden}
    passed = all(found.values()) and not any(forbidden.values()) and ordered is not False and not result["refusal"]
    return {**result, "pass": passed, "required": found, "forbidden": forbidden,
            "ordered": ordered, "wording": case.wording, "metric": case.metric}


def separation_receipt(protocol):
    train_pool = {value for values in _VALUE_POOLS["train"].values() for value in values}
    dev_pool = {value for values in _VALUE_POOLS["development"].values() for value in values}
    heldout_pool = {value for values in _VALUE_POOLS["heldout"].values() for value in values}
    calibration_questions = {_normal(text) for group in (_CAL_TRAIN, _CAL_DEV, _CAL_HELDOUT) for values in group.values()
                             for text in values}
    write_questions = {_normal(text) for values in _OWNER_WRITE.values() for text in values}
    final_new = set()
    final_values = set()
    owner_dev = sequences(protocol, "development")[0]
    owner_dev_values = {record.value for record in (*owner_dev.preferences, *owner_dev.stable)}
    owner_dev_q = {_normal(case.query.text) for case in assessment(owner_dev, 3) if case.wording == "new"}
    counts = {}
    for sequence in sequences(protocol):
        values = {record.value for record in (*sequence.preferences, *sequence.stable)}
        if sequence.value_split == "new":
            if values & (train_pool | dev_pool | heldout_pool | final_values | owner_dev_values):
                raise ValueError("New owner values must be absent from pre-owner evaluation and other new owners")
            final_values |= values
        elif not values <= train_pool:
            raise ValueError("Known owner panel must contain only calibration-train values")
        own_counts = {}
        for version in protocol["panels"]["versions"]:
            for case in assessment(sequence, version):
                if case.wording == "new":
                    final_new.add(_normal(case.query.text))
                own_counts[case.metric] = own_counts.get(case.metric, 0) + 1
                if any(_value_occurrences(_normal(case.query.text), value) for value in
                       (*case.expected, *case.forbidden)):
                    raise ValueError("An evaluation query contains one of its answers")
            if any(len(case.expected) != 1 for case in training_cases(sequence, version, "T1")):
                raise ValueError("Owner-specific compositional answers are forbidden in T1 training")
        counts[sequence.name] = own_counts
    if (train_pool & (dev_pool | heldout_pool) or dev_pool & heldout_pool
            or (write_questions | calibration_questions | owner_dev_q) & final_new
            or write_questions & calibration_questions):
        raise ValueError("M7.1 fixture wording or value split leaked")
    return {"seeds": protocol["bridge_seeds"], "calibration_banks": {
        split: protocol["calibration"][split] for split in ("train", "development", "recombined", "heldout")},
        "sequences": counts, "new_answer_values": len(final_values),
        "new_question_wordings": len(final_new), "owner_t1_joint_answers": 0}
