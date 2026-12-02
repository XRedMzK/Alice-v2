"""Extract one asserted Alice attribute at the write boundary of the M9 runtime.

The caller supplies only a complete message from the authenticated user channel.
Alice's five fields have M8 semantics. The parser has no access to a reader,
evaluation data, current memories, owner identity or grants.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from geonamescache import GeonamesCache
from pymorphy3 import MorphAnalyzer

from training.m72_write import WRITE_FIELDS


@dataclass(frozen=True)
class Observation:
    domain: str
    value: str

    @property
    def canonical(self) -> str:
        # The qualified writer consumes one optional sentence-ending ASCII dot.
        # Supply that terminator when the literal value itself ends with a dot.
        terminator = "." if self.value.endswith(".") else ""
        return WRITE_FIELDS[self.domain][0] + self.value + terminator


# All productions are anchored to the complete turn, including its subject.
# Quotation of a whole utterance cannot match. A quoted atomic label can bind
# only after the utterance itself has established which attribute it names.
_NOW = r"(?:(?:теперь|сейчас|отныне) )?"
_LINK = r"(?:\s*[—–:-]\s*|\s+)"
_BADGE = r"(?:значк[ае]|значок|бейдж(?:ик)?[ае]?)"
_PREFIX = re.compile(
    r"^(?:алиса\s*[,!:]\s*|(?:кстати|да|нет|точнее|вернее|поправка|исправление|"
    r"поправлюсь|исправлюсь|уточню|я ошиб(?:ся|лась)|прошу запомнить|обновление)\s*[,!:]\s*|"
    r"(?:запомни(?:, пожалуйста)?|(?:я )?подтверждаю)(?:\s*[,!:]\s*(?:что )?| что )|"
    r"на самом деле,? |(?:с этого (?:момента|дня)|отныне|теперь|сейчас) )",
    re.IGNORECASE,
)

# Non-canonical word order, complements, and value morphology are handled at
# acquisition. The qualified memory receives its original atomic write format.
_SUBJECTS = {
    "preference": (
        rf"(?:ты {_NOW}(?:(?:больше всего|особенно|очень|сильнее всего) )?"
        r"(?:любишь|предпочитаешь|обожаешь|выбираешь)(?: больше всего)?|"
        r"(?:больше всего|из десертов|из сладкого|из сладостей) ты (?:любишь|предпочитаешь|выбираешь)|"
        rf"тебе {_NOW}(?:(?:особенно|очень|больше всего) )?(?:нравится|нравятся|по душе|по вкусу)|"
        r"(?:твой (?:новый )?любимый (?:десерт|продукт|напиток)|"
        r"твои любимые (?:десерты|сладости)|тво[её] (?:любимое (?:блюдо|лакомство|угощение)|предпочтение)|"
        r"твоя любимая (?:еда|сладость)))"
    ),
    "name": (
        rf"(?:(?:тво(?:его|ю) (?:кота|котика|кошку|кошечку)|твоего кот[её]нка|кота у тебя) {_NOW}(?:зовут|звать|кличут)|"
        r"(?:имя|кличка) (?:у )?тво(?:его|ей) (?:кота|кошки|котика|кот[её]нка)|"
        r"нов(?:ое имя|ая кличка) тво(?:его кота|ей кошки)|"
        rf"тво(?:й кот(?:ик|[её]нок)?|я кошка) {_NOW}(?:носит (?:имя|кличку)|отзывается на (?:имя|кличку)|"
        r"получил(?:а)? (?:новое имя|новую кличку)|зов[её]тся)|я да(?:л|ла) твоему коту (?:имя|кличку)|"
        r"у тебя (?:есть )?(?:кот|кошка|котик|кот[её]нок) по (?:кличке|имени)|"
        r"у тво(?:его кота|ей кошки) (?:имя|кличка))"
    ),
    "color": (
        rf"(?:(?:название (?:цвета|оттенка) |(?:новый )?(?:цвет|оттенок) )(?:у )?твоего {_BADGE}|"
        rf"у твоего {_BADGE} (?:новый )?(?:цвет|оттенок)|твой {_BADGE} (?:теперь )?(?:цвета|оттенка))"
        r"(?: (?:сменился|поменялся|изменился) на| называется| носит название)?"
    ),
    "place": (
        r"(?:твой (?:новый )?город(?: проживания)?|"
        r"тво[её] (?:новое )?место (?:жительства|проживания)|"
        r"город, (?:в котором|где) ты (?:сейчас )?(?:жив[её]шь|проживаешь),?)"
    ),
    "fact": (
        rf"(?:(?:на тво[её]м (?:жетоне|жетончике)|на жетоне у тебя|у тебя на жетоне) {_NOW}"
        r"(?:(?:написан[оа]|выбит[оа]?|выгравирован[оа]|начертан[оа]|стоит|значится)"
        r"(?: (?:слово|надпись|метка))?|слово|надпись|метка)|"
        r"(?:(?:новая )?надпись|слово|метка) на тво[её]м (?:жетоне|жетончике)|"
        r"твой жетон (?:носит надпись|подписан(?: словом)?)|ты носишь жетон с надписью)"
    ),
}
# A delimiter is required, so «ты любишься» never binds «ся» as a value.
_WRITES = tuple(
    (domain, re.compile(rf"(?P<head>{pattern})(?: (?:сейчас|теперь))?(?P<link>{_LINK})(?P<value>.+)", re.I))
    for domain, pattern in _SUBJECTS.items()
)
_RESIDENCE = re.compile(
    rf"ты {_NOW}(?:постоянно )?(?P<verb>жив[её]шь|проживаешь|переехала|переселилась|поселилась) "
    r"(?:в|во) (?P<city_marker>город(?:е)? )?(?P<value>.+)", re.I,
)
_BADGE_COLOR = tuple(re.compile(pattern, re.I) for pattern in (
    rf"(?:твой (?:значок|бейдж)|(?:значок|бейдж) у тебя) {_NOW}(?:стал )?(?P<value>[^ ,]+)(?: цвета)?",
    rf"у тебя {_NOW}(?P<value>[^ ,]+) (?:значок|бейдж)",
    r"я (?:покрасил[а]?|перекрасил[а]?) твой (?:значок|бейдж) в (?P<value>[^ ,]+) цвет",
))
_COLORS = re.compile(
    r"(?:(?:ярко|бледно|светло|т[её]мно|нежно|насыщенно)-)?"
    r"(?:белый|ч[её]рный|серый|красный|алый|розовый|рыжий|оранжевый|ж[её]лтый|"
    r"золотой|золотистый|зел[её]ный|салатовый|бирюзовый|голубой|синий|фиолетовый|"
    r"сиреневый|лиловый|коричневый|бежевый|бордовый|серебристый|малиновый|"
    r"рубиновый|янтарный|изумрудный|лазурный|багряный|пурпурный|медный|лимонный|"
    r"пунцовый|шоколадный|молочный|карамельный|вишн[её]вый|лавандовый|"
    r"кирпичный|ультрамариновый|сапфировый|охристый|табачный|маренго|хаки)", re.I,
)
_WORD = r"[A-Za-zА-Яа-яЁё0-9]+(?:[-‐‑][A-Za-zА-Яа-яЁё0-9]+)*"
_ATOM = re.compile(rf"{_WORD}(?: {_WORD}){{0,7}}")
# Scope and deixis can invalidate even an apparent noun phrase.
_UNRESOLVED = frozenset("""
не ни нет якобы будто вроде вроде-бы возможно наверно наверное кажется вероятно предположительно
может ли или либо если когда бы ведь только например допустим предположим возможно
правда верно шутка сарказм ирония цитата
это эти эту этот тот та те какой какая такое такой другой другая другое другую его её ее их себя
неизвестен неизвестна неизвестно неизвестны неизвестный неизвестная неизвестное возможный предполагаемый
ничего нечто что-то что-нибудь что-либо как-нибудь кого-то кому-то
maybe perhaps according supposedly never would probably reportedly or if allegedly
""".split())
_QUOTES = {"«": "»", "„": "“", "“": "”", '"': '"'}
_CORRECTION = re.compile(r"не (?P<old>.+?),\s*а (?P<new>.+)", re.I)
_CORRECTED_PREFERENCE = re.compile(
    r"ты (?:больше )?не (?:любишь|предпочитаешь) (?P<old>[^,]+),\s*(?:а |но )?"
    rf"(?:теперь )?(?:ты )?{_NOW}(?:любишь|предпочитаешь|обожаешь) (?P<new>.+)", re.I,
)
_ATTRIBUTION = re.compile(r"\b(?:с(?:о)? (?:[а-яё]+ )?(?:слов|точки зрения)|"
                          r"из (?:[а-яё]+ )?(?:рассказа|фантазии|сказки|слухов))\b", re.I)
_NOMINAL_HEAD = re.compile(r"^(?:тво(?:й|и|я|[её]) |(?:цвет|город|имя|кличка|надпись|слово)\b)", re.I)
# A nominal predicate may express an opinion or a relation instead of naming
# the attribute. Inflected forms are compared by lemma. These words never
# select a memory domain; the complete user-facing construction does that.
_ASSESSMENTS = frozenset("""
красивый некрасивый прекрасный великолепный превосходный необычный обыкновенный
необыкновенный интересный неинтересный скучный занятный привычный непривычный
замечательный странный загадочный таинственный удивительный восхитительный
приятный неприятный хороший плохой неплохой отличный ужасный спорный важный
удачный неудачный узнаваемый популярный редкий частый особенный обычный
модный известный сложный простой большой маленький разборчивый неразборчивый
непонятный понятный новый старый любимый нужный прежний временный
""".split())
_COMMENT_NOUNS = frozenset("""
предмет объект тема повод причина результат итог вопрос загадка
тайна секрет неизвестность сюрприз неожиданность дело проблема мечта
достоинство недостаток гордость прелесть радость красота загадочность
""".split())
_ATTRIBUTE_NOUNS = {
    "color": {"цвет", "оттенок", "расцветка"},
    "name": {"кличка", "имя", "прозвище"},
    "place": {"город", "место", "столица", "мегаполис", "посёлок", "пригород"},
    "preference": {"десерт", "еда", "лакомство", "сладость", "блюдо", "угощение", "предпочтение"},
    "fact": {"надпись", "слово", "буква", "метка", "фраза", "текст"},
}
_DIRECT_NAME = re.compile(r"\b(?:зовут|звать|кличут|зов[её]тся|отзывается|носит|получил[а]?|"
                          r"дал[а]?|по (?:кличке|имени))\b", re.I)
_WRITTEN = re.compile(r"\b(?:написан[ао]|выбит[оа]?|выгравирован[оа]|начертан[оа]|"
                      r"значится|подписан|носит|носишь)\b", re.I)
_SHADE_NAME = re.compile(r"^название | (?:называется|носит название)$", re.I)


@lru_cache(maxsize=1)
def _morph() -> MorphAnalyzer:
    return MorphAnalyzer()


@lru_cache(maxsize=1)
def _city_names() -> frozenset[str]:
    # Geox also covers countries, rivers and regions. An unqualified locative
    # must denote a city to enter the M8 residence slot.
    cyrillic = re.compile("[а-яё]", re.I)
    return frozenset(name.casefold() for city in GeonamesCache().get_cities().values()
                     for name in city["alternatenames"] if cyrillic.search(name))


def _noun_phrase(value: str, domain: str) -> str | None:
    if not _ATOM.fullmatch(value) or len(value) > 80 or _ATTRIBUTION.search(value):
        return None
    words = value.split()
    for index, word in enumerate(words):
        lower = word.casefold()
        if lower in _UNRESOLVED:
            return None
        if lower in {"с", "со", "из"} and domain == "preference" and 0 < index < len(words) - 1:
            continue
        if word.isdecimal() or not re.search("[А-Яа-яЁё]", word):
            continue
        # Prefer the most likely part of speech. This filters trailing clauses,
        # attribution and conditional modifiers while admitting new proper names.
        parses = _morph().parse(lower)
        tag = parses[0].tag
        if tag.POS not in {"NOUN", "ADJF", "PRTF", "NUMR", None} or "Apro" in tag:
            return None
        if index == len(words) - 1 and domain in {"name", "place"} and word.islower():
            if tag.POS == "ADJF" and not any("Geox" in p.tag or "Name" in p.tag for p in parses):
                return None
            if domain == "name" and tag.POS == "NOUN" and not any(
                    {"sing", "nomn"} in p.tag for p in parses):
                return None
    return value


def _commentary(value: str, domain: str, marked: bool) -> bool:
    words = value.split()
    parses = [_morph().parse(word)[0] for word in words]
    head = next((p.normal_form for p in parses if p.tag.POS == "NOUN"), None)
    if domain in {"name", "place"} and len(words) == 1 and value.istitle():
        return False
    if head in _COMMENT_NOUNS or head in _ATTRIBUTE_NOUNS[domain]:
        return True
    if len(words) == 1:
        parsed = parses[0]
        if parsed.normal_form in _ASSESSMENTS:
            return True
        # Without an assignment marker, a bare adjective describes the field.
        # Admit a recognized hue; unusual shade names can use explicit naming
        # or a marked assignment. Inflected known names remain admissible.
        if not marked and parsed.tag.POS in {"ADJF", "PRTF"}:
            return not (domain == "color" and _COLORS.fullmatch(parsed.normal_form))
    if domain == "place" and not marked and not words[0][:1].isupper():
        return value.casefold() not in _city_names()
    # E.g. «приятный и редкий» or «красивый необычный». A descriptive
    # adjective modifying an actual value («необычный чизкейк») is fine.
    return not head and any(p.normal_form in _ASSESSMENTS for p in parses)


def _bound_value(text: str, domain: str, head: str, marked: bool) -> str | None:
    named_shade = domain == "color" and bool(_SHADE_NAME.search(head))
    if text[:1] in _QUOTES and text.endswith(_QUOTES[text[0]]):
        if domain not in {"name", "fact"} and not named_shade:
            return None
        literal = text[1:-1].strip()
        if re.fullmatch(_WORD, literal) and len(literal) <= 80:
            return literal
        return _noun_phrase(literal, domain)
    noun_predicate = (
        domain == "place" or domain == "color" and not named_shade
        or domain == "preference" and bool(_NOMINAL_HEAD.match(head))
        or domain == "name" and not _DIRECT_NAME.search(head)
        or domain == "fact" and not _WRITTEN.search(head)
    )
    if noun_predicate and _ATOM.fullmatch(text) and _commentary(text, domain, marked):
        return None
    return _noun_phrase(text, domain)


def _match_value(text: str, domain: str, head: str, marked: bool) -> str | None:
    correction = _CORRECTION.fullmatch(text)
    if correction:
        if not _bound_value(correction["old"], domain, head, True):
            return None
        text = correction["new"]
    return _bound_value(text, domain, head, marked)


def _case_like(word: str, source: str) -> str:
    if source.isupper():
        return word.upper()
    if source.istitle():
        return word.title()
    if source[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def _city(value: str, case: str) -> str | None:
    """Resolve a declined city only when the dictionary identifies the place."""
    if not _ATOM.fullmatch(value):
        return None
    words = value.split()
    parses = [p for p in _morph().parse(words[-1]) if "Geox" in p.tag and case in p.tag]
    names = {form.word for p in parses if (form := p.inflect({"nomn"}))}
    if len(names) != 1:
        return None
    city = [_case_like(next(iter(names)), words[-1])]
    for word in reversed(words[:-1]):
        if not word[:1].isupper():
            return None
        adjectives = [p for p in _morph().parse(word) if p.tag.POS == "ADJF" and case in p.tag]
        target = {"nomn", parses[0].tag.number}
        if parses[0].tag.number == "sing":
            target.add(parses[0].tag.gender)
        forms = {form.word for p in adjectives if (form := p.inflect(target))}
        if len(forms) != 1:
            return None
        city.insert(0, _case_like(next(iter(forms)), word))
    return " ".join(city)


def classify_utterance(text: str) -> Observation | None:
    """Return an atomic affirmative statement; ambiguous or out-of-scope turns abstain."""
    if (not isinstance(text, str) or len(text) > 384
            or any(unicodedata.category(c) in {"Cc", "Cf", "Zl", "Zp"} for c in text)):
        return None
    text = " ".join(unicodedata.normalize("NFC", text).split())
    text = text.removesuffix(".") if text.endswith(".") else text.removesuffix("!")
    while match := _PREFIX.match(text):
        text = text[match.end():]
    # M8's explicit move notice contains a semicolon; arbitrary joined statements
    # are outside the single-observation contract.
    text = re.sub(r"^ты переехала; твой город проживания теперь ", "Твой город проживания ", text, flags=re.I)
    if city := _RESIDENCE.fullmatch(text):
        case = "accs" if city["verb"].casefold() in {"переехала", "переселилась"} else "loct"
        value = _city(city["value"], case)
        if value and not city["city_marker"] and value.casefold() not in _city_names():
            return None
        return Observation("place", value) if value else None
    if correction := _CORRECTED_PREFERENCE.fullmatch(text):
        if _noun_phrase(correction["old"], "preference"):
            value = _noun_phrase(correction["new"], "preference")
            return Observation("preference", value) if value else None
    for domain, pattern in _WRITES:
        if match := pattern.fullmatch(text):
            raw_value = match["value"].strip()
            marked = bool(match["link"].strip() or _CORRECTION.fullmatch(raw_value)
                          or match["head"].casefold().endswith(" на"))
            if _NOMINAL_HEAD.match(match["head"]):
                marked = marked or raw_value.casefold().startswith("это ")
                raw_value = re.sub(r"^это ", "", raw_value, flags=re.I)
            value = _match_value(raw_value, domain, match["head"], marked)
            return Observation(domain, value) if value else None
    for pattern in _BADGE_COLOR:
        if match := pattern.fullmatch(text):
            word = match["value"]
            for parsed in _morph().parse(word):
                if parsed.tag.POS == "ADJF" and _COLORS.fullmatch(parsed.normal_form):
                    value = word if _COLORS.fullmatch(word) else _case_like(parsed.normal_form, word)
                    return Observation("color", value)
    return None
