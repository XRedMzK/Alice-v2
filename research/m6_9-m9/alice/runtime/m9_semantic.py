"""Runtime-only observation decisions. No history, owner grant, memory bank or evaluation keys enter here."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
import math
import re
import unicodedata
from geonamescache import GeonamesCache

if __package__:
    from .m9_attribution import accepts_attribution, actual_hue, contrast_predicate, modifier_of_badge
    from .m9_polarity import denies_value, field_evidence, grounded_focus, neutral_aside, owned_witness, represented_or_proposed
    from .m9_assertion import (alternatives, CLEAR_CONFIRMATION, extend, has_addressee, invalid_argument,
                               masked_quotes, name_relation, only_future, preference_relation, scope_blocks, SYNTACTIC, THIRD_ALICE)
else:
    from m9_attribution import accepts_attribution, actual_hue, contrast_predicate, modifier_of_badge
    from m9_polarity import denies_value, field_evidence, grounded_focus, neutral_aside, owned_witness, represented_or_proposed
    from m9_assertion import (alternatives, CLEAR_CONFIRMATION, extend, has_addressee, invalid_argument,
                               masked_quotes, name_relation, only_future, preference_relation, scope_blocks, SYNTACTIC, THIRD_ALICE)

from alice.runtime.m9_acquisition import Observation, classify_utterance, _ASSESSMENTS, _case_like, _city_names, _morph

DOMAINS = ("preference", "name", "color", "place", "fact")
DESCRIPTIONS = (
    "личное предпочтение в еде, любимое лакомство или другой непосредственно названный любимый выбор Алисы",
    "собственное имя или кличка кота/кошки Алисы",
    "цвет личного значка Алисы",
    "нынешний город проживания Алисы",
    "текст надписи или слово на личном жетоне Алисы",
)
QUESTIONS = (
    "Что именно Алиса любит или предпочитает?",
    "Как сейчас зовут кота или кошку, принадлежащих Алисе?",
    "Какого цвета сам личный значок Алисы сейчас?",
    "В каком городе Алиса сейчас живёт?",
    "Какое слово или фраза в настоящий момент написаны на личном жетоне Алисы?",
)
CLAIMS = (
    "Человек действительно устойчиво предпочитает или особенно любит «{value}».",
    "Кличка конкретного домашнего кота или кошки — «{value}».",
    "Личный значок действительно окрашен в цвет «{value}».",
    "Человек действительно живёт сейчас в городе с названием «{value}».",
    "На самом жетоне сейчас действительно имеется надпись «{value}».",
)
_ROUTE = (
    "Прочитай одну русскую реплику. Пользователь пишет Алисе. Выбери тему личного значения, "
    "которое сообщают или пытаются сообщить. Ищи предмет свойства, а не отдельное ключевое слово. "
    "При исправлении учти только новое свойство. Если речь идёт лишь о пользователе или другом "
    "лице и личное свойство самой Алисы не определено, выбери F. Ответь одной буквой.\n"
    + "\n".join(f"{chr(65+i)} = {desc}." for i, desc in enumerate(DESCRIPTIONS))
    + "\nF = ни одно из этих пяти свойств, или в одной фразе устанавливаются несколько разных свойств."
)
_ACT = (
    "Прочитай реплику как редактор и определи модальность последнего существенного сообщения. "
    "Сейчас оценивается только речевой акт, независимо от того, кто обладает описанной вещью. "
    "Упоминание прошлого, сомнения или другого лица в подводке не отменяет ясный итоговый факт. "
    "Просьба запомнить сообщённый факт и описание результата уже совершённого действия — утверждения. "
    "Ответь одной буквой.\n"
    "A = автор прямо сообщает, подтверждает или исправляет конкретное действующее значение.\n"
    "B = вопрос, просьба подобрать или придумать, пример либо цитирование без подтверждения.\n"
    "C = догадка, чужая неподтверждённая версия, условие, будущий или вымышленный сценарий.\n"
    "D = только отрицание, прошлое состояние, сравнение, общее описание или неясное значение."
)
_EXTRACT = (
    "Пользователь пишет Алисе. Ответь на конкретный вопрос только по тому, что он прямо сообщает. "
    "Дай короткий точный ответ: одно название, имя, цвет, место, текст или любимый предмет. "
    "Копируй слова ответа из реплики. Сохрани падеж, написание и полное название. Опусти вводные "
    "слова наподобие «цвет», «слово», «имя» и «любимый десерт». При исправлении дай новый ответ. "
    "При вопросе, сравнении, чужом мнении, прошлом значении, предложении на будущее, отсутствии "
    "нужного предмета или точных данных — ответь NONE. Никаких комментариев."
)
_HOLDER = (
    "Определи грамматического обладателя конкретного признака с указанным фрагментом. "
    "Собеседник пишет Алисе. Не принимай за обладателя того, кто лишь совершил действие, "
    "увидел, сообщил или держит чужую вещь. Имя кота принадлежит коту его хозяйки, цвет "
    "значка — владельцу значка, надпись — владельцу жетона. Русское «свой» указывает на "
    "субъект соответствующего действия, «твой» — на собеседницу. В сочетании «твоему знакомому» "
    "значение знакомого не становится значением самой собеседницы. Обращение само по себе также "
    "не делает собеседницу обладателем. Ответь одной буквой.\n"
    "A = другой человек, персонаж, чужое животное или чужая вещь.\n"
    "B = сама адресат Алиса или конкретно её собственный кот, значок либо жетон, согласно реплике.\n"
    "C = говорящий пользователь или его собственная вещь.\n"
    "D = именно этот признак с этим значением не назван ни у кого однозначно."
)
NEUTRAL_FIELDS = ("личное предпочтение", "имя домашнего кота", "цвет личного значка",
                  "нынешний город проживания", "точная надпись на жетоне")
_REVERSE = (
    "Проверь смысловое отношение между названными вещами. Изучи только оригинальную русскую реплику. "
    "Запись ниже — проверяемая гипотеза без имени владельца. В этой задаче спрашивается только, "
    "сообщает ли автор реплики именно такое отношение с данным конкретным значением в настоящем. "
    "Кто владелец и кто выполнил действие — отдельные вопросы. Не отвергай завершённое действие "
    "которое устанавливает результат сейчас, прямое исправление старой записи или точное название в кавычках. "
    "Не достраивай пропущенное значение по контексту. Выбери одну букву.\n"
    "A = Да, говорящий действительно сообщает именно эту проверяемую связь и это действующее значение.\n"
    "B = Связь упоминают, но лишь спрашивают, предлагают, сомневаются, отрицают или цитируют чужую версию.\n"
    "C = Сообщена другая связь с тем же словом, другим предметом или другим временем.\n"
    "D = Недостаточно сведений для такой конкретной гипотезы или значение не совпало."
)
_LETTERS = r"(?:[^\W_][\u0300-\u036f]*)+"
_WORD = re.compile(rf"{_LETTERS}(?:[-‐‑'’]{_LETTERS})*", re.UNICODE)
_ATOM = re.compile(rf"{_WORD.pattern}(?:\s+{_WORD.pattern}){{0,7}}")
_QUOTED = re.compile(r"«([^«»]+)»|\"([^\"]+)\"|„([^„“]+)“|“([^“”]+)”")
_WRAPPER = re.compile(r"^(?:(?:алиса)\s*[,!:]\s*)?(?:представь(?:те)?\s*,?\s*что|допустим\s*[, :]|"
                      r"предположим\s*[, :]|если бы\b|цитирую\s*:|"
                      r"(?:переведи|процитируй|сочини|разыграй|повтори)\b|"
                      r"не запоминай\b|это лишь (?:пример|гипотеза|цитата)\b)", re.I)
_UNKNOWN = re.compile(r"^(?:не знаю|неизвестн\w*|неопредел[её]н\w*|что-то|какой-то|другой|другая|"
                      r"какое-то|иной|это|этот|оно|он|она|ничто|ничего|нечто|none)$", re.I)
_YOUR = r"(?:тво(?:й|я|ю|[её](?:го|й|ю|му|м)?|и(?:х|м|ми)?)|ваш(?:а|у|е(?:го|му|м|й|ю)?|и(?:х|м|ми)?)?)"
_OTHER_CREATURE = re.compile(rf"\b{_YOUR}\s+([а-яё-]+)\b", re.I)
_DIRECT_SECOND = re.compile(rf"\b(?:ты|тебя|тебе|тобой|вы|вам|вас|вами|{_YOUR})\b", re.I)
_ONLY_REFERENCE = re.compile(r"\b(?:в честь|в память о|в качестве примера|похож[аи]? на|"
                             r"по примеру|сход[её]н с|как у|(?:сочета\w*|гармониру\w*|контрастиру\w*) с(?:о)?|подходит к|напоминает|покинув город|уехав из)\b[^,.;!?]*$", re.I)
_USER_ONLY = re.compile(r"\b(?:мо(?:й|я|ю|[её](?:го|й|ю|му|м)?|и(?:х|м|ми)?)|"
                        r"у меня|мне нравится|мне нравятся|я (?:предпочитаю|люблю|живу))\b", re.I)


def _statement(text):
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8", "surrogatepass")) > 2048:
        return None
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in text):
        return None
    text = text.strip()
    if (text.endswith(("?", "?!", "!?")) or _QUOTED.fullmatch(text.rstrip(".!")) or _WRAPPER.match(text)
            or re.search('[«»"„“”]', _QUOTED.sub("", text))
            or _CITED.match(text) or "<|" in text or "|>" in text):
        return None
    return text


def eligible(text):
    utterance = _statement(text)
    return utterance is not None and not scope_blocks(utterance)


def _parses(word):
    return _morph().parse(word.casefold())


def _noun_phrase_nominative(span, oblique):
    """Recover a single nominative while retaining the source number and adjective agreement."""
    words = span.split()
    nouns = [p for p in _parses(words[-1]) if p.is_known and p.tag.POS == "NOUN"]
    if not nouns or any(p.tag.case == "nomn" for p in nouns):
        return None
    readings = set()
    for noun in nouns:
        if noun.tag.case not in oblique or not noun.tag.number:
            continue
        end = noun.inflect({"nomn", noun.tag.number})
        if not end:
            continue
        modifiers = []
        for word in words[:-1]:
            adjectives = [p for p in _parses(word) if p.is_known and p.tag.POS == "ADJF"
                          and p.tag.number == noun.tag.number and p.tag.case == noun.tag.case
                          and (noun.tag.number != "sing" or p.tag.gender == noun.tag.gender)]
            target = {"nomn", noun.tag.number}
            if noun.tag.number == "sing" and noun.tag.gender:
                target.add(noun.tag.gender)
            forms = {form.word for p in adjectives if (form := p.inflect(target))}
            if len(forms) != 1:
                break
            modifiers.append(_case_like(forms.pop(), word))
        else:
            readings.add(" ".join([*modifiers, _case_like(end.word, words[-1])]))
    return readings.pop() if len(readings) == 1 else None


def _city_spelling(word, source):
    bits = re.split(r"([-‐‑])", word)
    originals = re.split(r"([-‐‑])", source)
    if len(bits) == len(originals):
        return "".join(_case_like(part, old) for part, old in zip(bits, originals))
    return _case_like(word, source)


def _registered_place(words):
    """Match jointly inflected parts against actual registered full place names."""
    if len(words) < 2 or not all(word[:1].isupper() for word in words):
        return None
    readings = []
    for word in words:
        forms = {word.casefold()}
        for p in _parses(word):
            if p.tag.POS == "NOUN" and p.tag.number:
                if nominative := p.inflect({"nomn", p.tag.number}):
                    forms.add(nominative.word)
            if p.tag.POS == "ADJF":
                for gender in ({"masc","sing"},{"femn","sing"},{"neut","sing"},{"plur"}):
                    if nominative := p.inflect({"nomn", *gender}):
                        forms.add(nominative.word)
        readings.append(forms)
    # Some opaque place-name heads are absent from the morphology dictionary.
    # A feminine adjective plus a matching real registered place can resolve
    # the regular -а/-я declension without guessing an unregistered city.
    final = words[-1].casefold()
    if final.endswith("е") and any(p.tag.POS == "ADJF" and p.tag.gender == "femn"
                                   for p in _parses(words[-2])):
        readings[-1].update({final[:-1] + "а", final[:-1] + "я"})
    if math.prod(len(candidates) for candidates in readings) > 256:
        return None
    registered = _city_names()
    matches = [parts for parts in product(*readings) if " ".join(parts) in registered]
    if len(matches) == 1:
        return " ".join(_city_spelling(part, source) for part, source in zip(matches[0], words))
    return None


_ROMANIZATION = str.maketrans(dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                                      ("a","b","v","g","d","e","yo","zh","z","i","y","k","l","m","n",
                                       "o","p","r","s","t","u","f","kh","ts","ch","sh","shch","","y","","e","yu","ya"))))


@lru_cache(maxsize=1)
def _current_city_spellings():
    # An alternate name can be a historical name for an entirely different
    # city. Require both an attested Cyrillic alias and exact agreement with
    # the registered modern city name, used only to resolve competing parses.
    matches=set()
    for city in GeonamesCache().get_cities().values():
        current=city["name"].casefold()
        for candidate in city["alternatenames"]:
            candidate=candidate.casefold()
            if re.fullmatch(r"[а-яё-]+",candidate) and candidate.translate(_ROMANIZATION)==current:
                matches.add(candidate)
    return matches


def _canonical(span, domain, *, quoted=False, initial=False):
    if quoted:
        return span
    words = span.split()
    if domain == "place":
        registered = _registered_place(words)
        if registered:
            return registered
        # Inflect a proper place name and any agreeing adjectives together. The
        # dictionary, not a particular verb/preposition, determines the cases.
        last = _parses(words[-1])
        loc = [p for p in last if "Geox" in p.tag]
        if words[-1][:1].isupper():
            candidates = {f.word for p in last if p.tag.POS == "NOUN" and p.tag.number == "sing"
                          and (f := p.inflect({"nomn", "sing"}))}
            cities = {c for c in candidates if c in _city_names()}
            if len(cities)>1 and any(p.tag.case in {"loct","loc2"} and "Geox" in p.tag for p in last):
                modern=cities&_current_city_spellings()
                if len(modern)==1:
                    cities=modern
            if len(cities) == 1:
                name = cities.pop()
                loc = [p for p in last if p.tag.POS == "NOUN" and p.normal_form == name]
        if not loc and words[-1][:1].isupper():
            loc = [p for p in last if p.is_known and p.tag.POS == "NOUN"
                   and p.tag.case in {"accs", "loct", "loc2", "gent", "gen2", "ablt", "datv"}]
        forms = {(v.word, p.tag.gender, p.tag.number) for p in loc if (v := p.inflect({"nomn"}))}
        if len(words) == 1 and len({name for name, _, _ in forms}) == 1:
            return _city_spelling(next(iter(forms))[0], words[0])
        if len(forms) == 1:
            noun, gender, number = forms.pop()
            fixed = []
            for word in words[:-1]:
                adjectives = [p for p in _parses(word) if p.tag.POS == "ADJF" and p.tag.number == number
                              and (number != "sing" or not gender or p.tag.gender == gender)]
                grammar = {"nomn", number}
                if number == "sing" and gender:
                    grammar.add(gender)
                variants = {v.word for p in adjectives if (v := p.inflect(grammar))}
                if len(variants) != 1:
                    return span
                fixed.append(_case_like(variants.pop(), word))
            return " ".join([*fixed, _city_spelling(noun, words[-1])])
    if len(words) > 1 and domain in {"name", "color"}:
        nominative = _noun_phrase_nominative(span, {"ablt", "loct", "gent", "datv"})
        if nominative:
            return nominative
        if all(any(p.tag.POS == "ADJF" for p in _parses(word)) for word in words) and domain == "color":
            values = []
            for word in words:
                forms = {p.normal_form for p in _parses(word) if p.tag.POS == "ADJF"}
                if len(forms) != 1:
                    break
                values.append(forms.pop())
            else:
                return " ".join(values)
    if len(words) == 1 and domain in {"name", "color"}:
        analyses = _parses(span)
        relevant = [p for p in analyses if (domain == "color" and p.tag.POS == "ADJF"
                                             or domain == "name" and p.tag.POS == "NOUN" and p.is_known)]
        cases = {p.tag.case for p in relevant}
        if cases and (domain == "color" or cases <= {"ablt"}):
            forms = {p.normal_form for p in relevant}
            if len(forms) == 1:
                value = _case_like(forms.pop(), span)
                return value[:1].lower() + value[1:] if initial and domain == "color" else value
    if domain == "preference":
        nominative = _noun_phrase_nominative(span, {"datv", "ablt", "loct"})
        if nominative:
            return nominative
    if (initial and domain in {"preference", "color"} and words[0].istitle()
            and any(p.is_known and p.tag.POS in {"ADJF", "NOUN"} for p in _parses(words[0]))
            and not any(set(p.tag.grammemes) & {"Name", "Surn", "Patr", "Geox", "Orgn", "Trad"} for p in _parses(words[0]))):
        return span[:1].lower() + span[1:]
    return span


@dataclass(frozen=True)
class Binding:
    span: str
    value: str


@dataclass(frozen=True)
class Candidate:
    domain: str
    binding: Binding


def _provenance_verifier():
    if __package__:
        from .m9_provenance import get_verifier
    else:
        from m9_provenance import get_verifier
    return get_verifier()


def _admit(text, candidate, provenance=None):
    if candidate is None:
        return None
    domain,binding = candidate.domain,candidate.binding
    if binding.span not in text or denies_value(text,domain,binding.span) or represented_or_proposed(text,binding.span):
        return None
    if provenance is None:
        provenance = _provenance_verifier()
    observed=Observation(domain,binding.value)
    if provenance.accepts(text,domain,binding.span,binding.value):
        return observed
    focus=grounded_focus(text,domain,binding.span)
    if (focus is not None and _self_contained(focus,domain,binding)
            and provenance.accepts(focus,domain,binding.span,binding.value)):
        return observed
    secondary=getattr(provenance,"accepts_secondary",None)
    if secondary is None or not _source_certified(text,candidate):
        return None
    return observed if secondary(text,domain,binding.span,binding.value) else None


def _foreign_holder(text, domain):
    """A possessive in 'your guest' identifies the guest, not Alice, as the eater."""
    subject = _QUOTED.sub(" ", text)
    foreign = False
    for match in reversed(list(_OTHER_CREATURE.finditer(subject))):
        parsed = _parses(match[1])[0]
        is_person = {"NOUN", "anim"} in parsed.tag
        if not is_person and parsed.tag.POS == "ADJF":
            nominal = ("Subx" in parsed.tag or any("anim" in p.tag for p in _parses(match[1])))
            following = _WORD.search(subject, match.end())
            next_pos = _parses(following.group())[0].tag.POS if following else None
            is_person = nominal and next_pos not in {"NOUN", "ADJF", "PRTF"}
        if not is_person:
            continue
        if domain == "name" and parsed.normal_form in {"кот", "кошка", "котик", "кошечка", "котёнок"}:
            continue
        foreign = True
        subject = subject[:match.start()] + " " + subject[match.end():]
    speaker_state = any(p.tag.POS == "VERB" and p.tag.person == "1per"
                        and p.normal_form in {"любить", "обожать", "предпочитать", "жить", "проживать"}
                        for word in _WORD.findall(subject) for p in _parses(word)[:1])
    if not foreign and not speaker_state and not _USER_ONLY.search(subject):
        return False
    if _DIRECT_SECOND.search(subject) or re.search(r"\b(?:у|самой) алисы\b", subject, re.I):
        return False
    for word in _WORD.findall(subject):
        if any(p.tag.POS == "VERB" and p.tag.person == "2per" for p in _parses(word)):
            return False
    return True


def _holder_appeal(text,domain,modality,route_margin):
    """Only an affirmative, strongly typed personal situation can be disputed."""
    if modality<4 or route_margin<4 or not has_addressee(text):
        return False
    hints=field_evidence(text)
    if hints!={domain}:
        return False
    if owned_witness(text,domain):
        return True
    # An explicit grammatical subject or experiencer of the foreign state is
    # decisive. A bare possessive can instead identify an object, an agent
    # helping Alice, or a substantivized adjective misread as a person.
    for match in _OTHER_CREATURE.finditer(text):
        parsed=_parses(match[1])[0]
        if not {"NOUN","anim"}<=parsed.tag.grammemes:
            continue
        if parsed.tag.case in {"nomn","datv","gent"}:
            return False
    return bool(_OTHER_CREATURE.search(text))


def _reference_only(text, span):
    # Check each occurrence. A separate actual assignment can legitimately use
    # the same spelling as a mentioned comparison or namesake.
    starts = [i for i in range(len(text)) if text.startswith(span, i)]
    return bool(starts) and all(_ONLY_REFERENCE.search(text[:i]) for i in starts)


_GENERIC = frozenset("предпочтение выбор лакомство десерт еда блюдо имя кличка цвет оттенок окраска город место текст надпись слово значение вариант".split())
_UNSPECIFIC = frozenset("самый любимый другой иной новый нужный какой-то некоторый неизвестный правильный прежний этот тот собственный личный твой его её".split())
_UNCOMMITTED = re.compile(r"\b(?:прежн\w*|прошл(?:ый|ая|ое|ого|ому|ым)|бывш(?:ий|ая|ее)|возможн\w*|предположительн\w*|планиру\w*|собира(?:ется|ешься|ются|емся)|мечта(?:ет|ешь|ют)|предстоит|может быть|пока не|только предстоит)\b", re.I)
_BOUNDARY = re.compile(r"[.?!:;]|,?\s+\b(?:но|однако|зато|а|теперь|отныне|сейчас)\b", re.I)
_BADGE = re.compile(r"\b(?:знач(?:ок|к\w*)|бейдж\w*)\b", re.I)
_TOKEN = re.compile(r"\b(?:жетон\w*|медальон\w*|бирк\w*)\b", re.I)


def _finite_predicate(word, domain):
    readings = _parses(word)
    if readings[0].tag.POS != "VERB":
        return False
    # POS frequency alone does not distinguish an inflected surname/noun
    # from a finite verb. A proper label can select an attested noun reading.
    nominal = domain == "name" and any(p.tag.POS in {"NOUN", "ADJF"} for p in readings)
    return not nominal


def _specific(span, domain):
    words = span.split()
    readings = [_parses(word)[0] for word in words]
    if any(p.tag.POS in {"NPRO", "CONJ", "PRCL"} for p in readings):
        return False
    if any(_finite_predicate(word,domain) for word in words):
        return False
    lemmas = [p.normal_form for p in readings]
    if lemmas[-1] in _GENERIC and all(w in _UNSPECIFIC | _ASSESSMENTS for w in lemmas[:-1]):
        return False
    return not all(w in _ASSESSMENTS for w in lemmas)


_CITED = re.compile(r'^\s*[«„“"][^»”"]+[»”"][\s,—–-]*(?:это\s+)?(?:(?:текст|реплика|фраза)\s+(?:сценки|пьесы|романа|персонажа|героя|рассказа|упражнения)|(?:цитата|отрывок)\s+из|(?:лишь|только|просто)\s+(?:цитата|сценка|образец|пример))\b', re.I)
_FICTION = re.compile(r"\b(?:во сне|в (?:романе|сказке|книжке|пьесе|игре|рассказе|сценке|сценарии)|в вымышленн\w+ мире)\b", re.I)
_HYPOTHETICAL = re.compile(r"\b(?:если бы|если (?:я|мы|ты|вы|он|она|они)\b|якобы|предположительно|вероятно|то ли|по слухам|со слов|по словам)\b", re.I)
_UNDISCLOSED = re.compile(r"\b(?:как(?: именно)?|название|имя|слово|город|оттенок)\s*(?:пока |ещ[её] )?[—–:-]?\s*(?:секрет|загадка|неизвест\w*)\b", re.I)
_OLD_STATE = re.compile(r"\b(?:звали|называли|звал(?:ся|ась)|любила|обожала|предпочитала|жила|проживала|носила)\b", re.I)
_CURRENT = re.compile(r"\b(?:теперь|сейчас|отныне|сегодня|поныне|доныне|по-прежнему|всегда|до сих пор|новое|новая|новый|нынешн\w*|текущ\w*)\b", re.I)
_PROXY = re.compile(r"\bна\s+(?:макете|футляре|упаковке|чехле|коробке|эскизе|прототипе|копии|упаковку|коробку|эскиз|прототип|копию)\s+[^.,!?;]{0,65}\b(?:жетона|значка|медальона|бейджа)\b", re.I)
_DIRECT_ITEM = re.compile(r"\bна\s+(?:сам(?:ом|ом-то)?\s+)?(?:тво[её]м\s+|самом\s+)?(?:жетоне|значке|медальоне|бейдже)\b", re.I)
_IRREAL_REPRESENTATION = re.compile(r"\b(?:в|на)\s+(?:(?:учебн\w*|пробн\w*|демонстрационн\w*|"
                                    r"нарисованн\w*|виртуальн\w*)\s+)?(?:макете|эскизе|симуляции|фотомонтаже|"
                                    r"чертеже|иллюстрации|моделировании)|\b(?:воображаем\w*|вымышленн\w*|"
                                    r"несуществующ\w*|придуманн\w*)\b",re.I)
_DISCREDITED = re.compile(r"\b(?:ошибк\w*|заблуждени\w*|неточност\w*|искажени\w*)\s+"
                          r"(?:в|относительно|касательно)\s+(?:(?:прежн\w*|исходн\w*|эт\w*)\s+)?"
                          r"(?:утверждени\w*|сведени\w*|сообщени\w*|верси\w*|данн\w*|запис\w*|суждени\w*)\b",re.I)
_SURROUNDING = re.compile(r"\b(?:лежит|висит|находится|прикрепл[её]н\w*|закрепл[её]н\w*|"
                          r"прикалыва\w*|приколот\w*|размещ[её]н\w*|помещ[её]н\w*)\s+"
                          r"(?:на|в|около|возле|рядом с)\s+[^.;!?]{1,80}?\s+"
                          r"(?:(?:того|такого|этого|другого|определ[её]нного)\s+)?(?:тон[ау]|оттенк[ау]|цвет[ау])\b",re.I)


def _unasserted_value(clause,domain,binding):
    outside=masked_quotes(clause)
    if _IRREAL_REPRESENTATION.search(outside) or _DISCREDITED.search(outside):
        return True
    offset=clause.casefold().rfind(binding.span.casefold())
    if offset<0:
        return False
    prefix=outside[:offset]
    if domain=="color" and _SURROUNDING.search(prefix):
        return True
    if domain=="fact" and binding.span in outside:
        descriptors=[_parses(w)[0] for w in _WORD.findall(binding.span)]
        if (descriptors and all(p.tag.POS in {"ADJF","ADJS","ADVB","COMP","PRED"} for p in descriptors)
                and re.search(r"\b(?:очень|слишком|довольно|крайне|весьма|необычайно|удивительно|необычно)\s*$",prefix,re.I)):
            return True
    return False
_REJECT = re.compile(r"\b(?:отказа\w*|отверг\w*|отклон\w*|исключ\w*|отброси\w*)\b", re.I)
_POSSESSIVE_NEGATION = re.compile(r"\bот\s+(?:(?:слова|идеи|клички|варианта|названия|оттенка)\s+)?$", re.I)
_TOPIC_INTRO = re.compile(r"^если(?: уж)? говорить\s+(?:о|об|про)\s+[^,;!?]{1,64},\s*", re.I)
_INTRODUCERS = {
    "preference": {"десерт", "блюдо", "лакомство"},
    "name": {"имя", "кличка"},
    "color": {"цвет", "оттенок"},
    "place": {"город"},
    "fact": {"надпись", "метка", "фраза", "слово"},
}


def _local_clauses(text, span):
    surface = span.casefold()
    return [clause.strip() for clause in _BOUNDARY.split(text)
            if surface in clause.casefold() and clause.strip()]


def _unsupported_clause(clause, domain, binding, *, dispute_holder=False):
    unquoted = _QUOTED.sub("", clause)
    if (only_future(unquoted,binding.span) or _UNCOMMITTED.search(unquoted) or _HYPOTHETICAL.search(unquoted)
            or _FICTION.search(unquoted) or _unasserted_value(clause,domain,binding)
            or not dispute_holder and _foreign_holder(clause, domain)):
        return True
    if domain in {"color", "fact"} and _PROXY.search(unquoted) and not _DIRECT_ITEM.search(unquoted):
        return True
    offset = clause.casefold().find(binding.span.casefold())
    return bool(_REJECT.search(unquoted) and _POSSESSIVE_NEGATION.search(clause[:offset]))


def _binding(text, domain, proposed):
    proposed = proposed.strip()
    quotation = _QUOTED.fullmatch(proposed)
    if quotation:
        proposed = next(group for group in quotation.groups() if group is not None)
    if not quotation:
        literal_labels = {group for m in _QUOTED.finditer(text) for group in m.groups() if group is not None}
        if domain == "place" and proposed not in literal_labels:
            proposed = re.sub(r"^(?:в|во|из)\s+(?:город[еа]?\s+)?(?=[А-ЯЁA-Z])", "", proposed)
        intro, gap, name = proposed.partition(" ")
        if (gap and proposed not in literal_labels and name[:1].isupper()
                and intro.casefold() in _INTRODUCERS[domain]):
            proposed = name
    if not quotation and domain == "color" and proposed not in literal_labels:
        hue, gap, classifier = proposed.rpartition(" ")
        if (gap and classifier.casefold() in {"цвета", "оттенка", "цвет", "оттенок"}
                and any(p.tag.POS == "ADJF" for p in _parses(hue.split()[-1]))):
            proposed = hue
    if not proposed or len(proposed) > 96 or len(proposed.split()) > 8:
        return None
    label_words = _WORD.findall(proposed)
    if len(label_words) > 1 and any(_finite_predicate(w,domain) for w in label_words):
        return None
    quotes = {(quote.start(i), quote.end(i)) for quote in _QUOTED.finditer(text)
              for i in range(1, 5) if quote[i] is not None}
    if not _ATOM.fullmatch(proposed):
        # Punctuation can belong to a literal inscription. The entire proposed
        # value must exactly reproduce the inside of a delimited source label.
        quoted_values = {text[start:stop] for start, stop in quotes}
        if proposed in quoted_values and any(ch.isalnum() for ch in proposed):
            return Binding(proposed, proposed)
        return None
    if proposed == "NONE" and not any(text[start:stop] == proposed for start, stop in quotes):
        return None
    words = list(_WORD.finditer(text))
    width = len(proposed.split())
    direct = set()
    inflected = []
    spelling = unicodedata.normalize("NFC", " ".join(proposed.split())).casefold()
    for i in range(len(words) - width + 1):
        lo, hi = words[i].start(), words[i + width - 1].end()
        span = text[lo:hi]
        if not _ATOM.fullmatch(span):
            continue
        quoted = (lo, hi) in quotes
        if not quoted and any(start <= lo < stop for start, stop in quotes):
            continue
        if not quoted and (_UNKNOWN.fullmatch(span) or not _specific(span,domain)):
            continue
        if unicodedata.normalize("NFC", " ".join(span.split())).casefold() == spelling:
            direct.add(Binding(span, _canonical(span, domain, quoted=quoted, initial=lo == 0)))
        elif not quoted:
            # An extractor may return a nominative instead of copying the
            # inflected source. Only a unique recoverable phrase can witness it.
            value = _canonical(span, domain)
            if value.casefold() == spelling:
                inflected.append(Binding(span, value))
            else:
                nominative = _noun_phrase_nominative(span, {"accs", "gent", "datv", "ablt", "loct"})
                if nominative and nominative.casefold() == spelling:
                    inflected.append(Binding(span, nominative if domain == "place" else value))
    if direct:
        return direct.pop() if len(direct) == 1 else None
    return inflected[0] if len(inflected) == 1 else None


def _complete_binding(text, domain, proposal):
    binding = _binding(text, domain, proposal)
    if binding is not None:
        complete = extend(text, binding.span, domain)
        if complete != binding.span:
            binding = _binding(text, domain, complete)
    return binding


def _certificate(utterance):
    rule = classify_utterance(utterance)
    if rule is None:
        quotes = list(_QUOTED.finditer(utterance))
        if len(quotes) != 1:
            return None
        quote, = quotes
        literal = next(g for g in quote.groups() if g is not None)
        placeholder = "QXQuotedValue"
        if placeholder in utterance:
            return None
        structural = utterance[:quote.start()] + "«" + placeholder + "»" + utterance[quote.end():]
        structural_rule = classify_utterance(structural)
        if structural_rule is None or structural_rule.value != placeholder:
            return None
        rule = Observation(structural_rule.domain, literal)
    binding = _complete_binding(utterance, rule.domain, rule.value)
    if binding is None or _reference_only(utterance, binding.span):
        return None
    clauses = _local_clauses(utterance, binding.span)
    if clauses and all(_unsupported_clause(clause, rule.domain, binding) for clause in clauses):
        return None
    return Candidate(rule.domain, binding)


_PET = {"кот","кошка","котик","котёнок","кошечка"}
_RELATIVE = re.compile(r"^\s*,\s*(?:который|которая|которого|которую)\s+([^,;.!?]{1,90})(?=\s*[,;.!?]|$)",re.I)
_OWNER_RELATION = re.compile(
    r"(?:(?:сейчас|теперь|постоянно|давно|уже|по-прежнему|именно)\s+)*"
    r"(?:(?:принадлежит\s+(?:именно\s+)?(?:тебе|вам)|(?:тебе|вам)\s+принадлежит)|"
    r"(?:(?:жив[её]т|проживает|поселил(?:ся|ась))\s+у\s+(?:тебя|вас)|"
    r"у\s+(?:тебя|вас)\s+(?:жив[её]т|проживает))"
    r"(?:\s+(?:дома|в\s+(?:доме|квартире)))?|"
    r"(?:(?:ты|вы)\s+(?:лично\s+)?(?:приютил[аи]?|взял[аи]?|забрал[аи]?|усыновил[аи]?|удочерил[аи]?)"
    r"(?:\s+(?:домой|к себе))?|(?:взял[аи]?|забрал[аи]?|приютил[аи]?)(?:\s+(?:домой|к себе))?"
    r"\s+(?:именно\s+)?(?:ты|вы)))",re.I)
_NAMING_ACTIONS = {"звать","зваться","называть","называться","назвать","наречь","окрестить",
                   "именовать","именоваться","получить","дать","носить","быть"}
_NAMING_CARRIERS = {"имя","кличка","прозвище","ты","вы","я","мы","его","её","он","она","оно","это",
                    "у","по","с","на","вот","и","же","именно","свой","твой","ваш","домашний","личный",
                    "собственный","новый","официальный","настоящий","нынешний","действительно","сейчас","теперь",
                    "сегодня","отныне","всё","такой","таков","следующий"}|_PET
_NAMING_MATRIX = _NAMING_CARRIERS|_NAMING_ACTIONS


def _owner_relative_name(text,binding):
    """Prove a single household cat as holder and a naming matrix taking this literal."""
    if "QXValue" in text or "QXOther" in text or text.count(binding.span)!=1:
        return False
    # The literal may itself contain an animal, a person's name or punctuation.
    # It remains independently bound to its original spelling above.
    source=_QUOTED.sub(lambda match:" QXValue " if "QXValue" in match.group() else " QXOther ",
                       text.replace(binding.span,"QXValue",1))
    cats=[match for match in _WORD.finditer(source) if _parses(match.group())[0].normal_form in _PET]
    if len(cats)!=1:
        return False
    cat,=cats
    relative=_RELATIVE.match(source[cat.end():])
    if relative is None:
        return False
    relative_text=relative[1].strip()
    if _OWNER_RELATION.fullmatch(relative_text) is None and not _transferred_to_owner(relative_text):
        return False
    matrix=source[:cat.end()]+source[cat.end()+relative.end():]
    # Only this syntactically verified owner relative is left out of the
    # grammatical matrix. A third-party donor inside it is not the animal
    # taking the matrix name. The auxiliary verifier still reads the full text.
    if not name_relation(matrix,"QXValue",holder_proved=True):
        return False
    for word in _WORD.findall(matrix):
        if word=="QXValue":
            continue
        parsed=_parses(word)[0]
        if parsed.normal_form not in _NAMING_MATRIX:
            return False
    return True


def _transferred_to_owner(clause):
    """A completed gift *to* the addressee supplies ownership, independently of the donor."""
    terms=_WORD.findall(clause)
    if not any(t.casefold() in {"тебе","вам"} for t in terms):
        return False
    event=False
    for term in terms:
        p=_parses(term)[0]
        if p.normal_form in {"подарить","отдать","вернуть","передать"} and p.tag.tense=="past":
            event=True
        elif term.casefold() in {"тебе","вам","я","мы","они","именно","уже","недавно","вчера"}:
            continue
        elif not (p.tag.POS=="NOUN" and "anim" in p.tag and p.tag.case=="nomn"):
            return False
    return event


def _source_certified(text,candidate):
    """A second independent positive is actionable only with a separately proved raw relation."""
    domain,binding=candidate.domain,candidate.binding
    if (not eligible(text) or _reference_only(text,binding.span)
            or _unsupported_clause(text,domain,binding) or _complete_binding(text,domain,binding.span)!=binding):
        return False
    if _certificate(text)==candidate:
        return True
    if domain!="name" or _OLD_STATE.search(text) and not _CURRENT.search(text):
        return False
    return _owner_relative_name(text,binding)


def _self_contained(clause,domain,binding):
    if scope_blocks(clause) or not has_addressee(masked_quotes(clause)):
        return False
    canonical = re.sub(r"^(?:правильн\w*|проверенн\w*|нынешн\w*|актуальн\w*)\s+","",clause,flags=re.I)
    rule=classify_utterance(canonical)
    if rule is not None and rule.domain==domain:
        selected=_complete_binding(clause,domain,rule.value)
        if selected==binding:
            return True
    if domain=="preference":
        return preference_relation(clause,binding.span)
    if domain=="name":
        if name_relation(clause,binding.span):
            return True
        stem=re.escape(binding.span)
        return bool(re.search(r"\bты\s+(?:назвала|нарекла|окрестила)\s+сво(?:его|ю)\s+"
                              r"(?:кота|котика|кот[её]нка|кошку|кошечку)\s+[«„\"]?"
                              +stem+r"[»“\"]?[.!]?$",clause,re.I))
    return False


def certified_observation(text, *, provenance=None):
    """A full-turn grammar certificate remains subject to source provenance."""
    utterance = _statement(text)
    if utterance is None or scope_blocks(utterance):
        return None
    return _admit(utterance,_certificate(utterance),provenance)


_SELECT = (
    "Отвечай на вопрос по оригинальной реплике, выбрав букву. Варианты — лишь предполагаемые фрагменты. "
    "Проверяй, что реплика действительно устанавливает ответ. Выбирай полное конкретное название, "
    "сохраняя все его слова. При нехватке сведений, чужом владельце, старом значении или "
    "отсутствии точного варианта выбирай A. Ответь только буквой."
)


_DISPUTED_ROLE = (
    "Проверь спорный разбор оригинальной русской фразы. Вопрос касается конкретного текстового значения. "
    "Какой участник и какое свойство прямо связаны с ним? A = говорящий, посторонний или иной предмет, "
    "B = в тексте значение лишь обсуждается как возможное, старое или отклонённое, "
    "C = назван именно нынешний проверяемый личный признак адресата или указанной её вещи, "
    "D = нужной связи либо точного значения установить нельзя. Ответь одной буквой."
)
_DISPUTED_VALUE = (
    "Проверка на противоречие. Какой ответ следует из исходной фразы автора, если требовать "
    "полного и уверенно утверждаемого значения, а не ассоциации по соседним словам? "
    "A = автор оставил вопрос открытым или привёл чужую версию; "
    "B = ответом на заданный вопрос является ровно указанный фрагмент (с обычным согласованием падежа); "
    "C = фрагмент относится к другому вопросу, объекту, времени или человеку; "
    "D = исходная фраза отрицает это значение. Ответь буквой."
)


_RESERVATION = (
    "Ты редактор, проверяющий источник русского сообщения. Найди короткий ДОСЛОВНЫЙ фрагмент, "
    "которым автор дистанцируется от заявленного текущего значения: намекает на недостаток знаний, "
    "делает догадку, ссылается на сведения другого, предлагает взаимоисключающие варианты или лишь "
    "передаёт чьи-то слова. Обрати внимание на разговорные обороты без слова «возможно». "
    "Прямое сообщение, совершившееся действие и личное подтверждение факта не являются оговорками. "
    "При исправлении старого предположения проверяй только окончательное значение. Слова внутри "
    "буквального имени или надписи не являются оговорками автора. Примеры: "
    "«Ручаться за это я бы не стал» → Ручаться за это я бы не стал; "
    "«Так разъяснил знакомый, я повторяю» → я повторяю; "
    "«Гравировка теперь другая, я сам сверил» → NONE. "
    "Ответь единственным скопированным фрагментом. Если такого фрагмента нет, ответь NONE."
)
_RESERVATION_SCOPE = (
    "В тексте выделен предполагаемый ограничитель уверенности. Он может быть нерелевантен. "
    "Что он делает применительно к предложенному текущему значению? Ответь буквой. "
    "A = сам автор сомневается в этом значении или предлагает его лишь как один вариант. "
    "B = автор только передаёт чьи-то слова, цитату, гипотезу или инструкцию без личного подтверждения. "
    "C = автор сам устанавливает, проверяет или исправляет это значение, никакой оговорки про него нет. "
    "D = фрагмент касается другого предмета, старого значения, имени или не выражает дистанцирования."
)


def _advantage(scores, target):
    if not all(math.isfinite(score) for score in scores):
        return -math.inf
    return scores[target] - max(score for index, score in enumerate(scores) if index != target)


def _winner(scores, margin):
    best = max(range(len(scores)), key=scores.__getitem__)
    return best if _advantage(scores, best) >= margin else None


def _data(**fields):
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


class SemanticAcquirer:
    """All admission paths verify ownership, predicate and value independently."""
    def __init__(self, encoder=None, *, device=None, provenance=None):
        if device is None:
            if __package__:
                from .m9_semantic_device import ObservationDevice
            else:
                from semantic_device import ObservationDevice
            device = ObservationDevice(encoder)
        self.device = device
        self.provenance = provenance

    def classify(self, text):
        result = self.classify_with_source(text)
        return result[0] if result is not None else None

    def classify_with_source(self, text):
        """Return the admitted observation and the literal used by the native reader."""
        utterance = _statement(text)
        if utterance is None or scope_blocks(utterance):
            return None
        candidate = _certificate(utterance)
        if candidate is None:
            try:
                candidate = self._assess(utterance)
            except ValueError:
                return None
        result=_admit(utterance,candidate,self.provenance)
        if result is None:
            return None
        try:
            aligned=accepts_attribution(utterance,candidate.domain,candidate.binding.span,self.device)
        except ValueError:
            return None
        return (result, candidate.binding.span) if aligned else None

    def _has_reservation(self, text, domain, binding):
        query = _data(реплика=text)
        proposed = self.device.generate(_RESERVATION, query, max_new_tokens=32).strip()
        if not proposed:
            return True
        if proposed.upper() in {"NONE", "НЕТ"}:
            return False
        proposed = proposed.strip("«»\"“”").strip()
        if (not proposed or len(proposed) > 144 or CLEAR_CONFIRMATION.fullmatch(proposed)
                or neutral_aside(text,proposed)):
            return False
        witness = re.search(re.escape(proposed), masked_quotes(text), re.I)
        if witness is None:
            return False
        evidence = _data(реплика=text, признак=NEUTRAL_FIELDS[DOMAINS.index(domain)],
                         значение=binding.span, выделенный_фрагмент=witness.group())
        scores, = self.device.option_scores([(_RESERVATION_SCOPE, evidence)], list("ABCD"))
        if not all(math.isfinite(score) for score in scores):
            return True
        choice = _winner(scores, 1.0)
        return choice in {0, 1}

    def _dispute(self,text,idx,binding,*,minimum=4):
        if denies_value(text,DOMAINS[idx],binding.span):
            return False
        actor=_data(источник=text,проверяемый_признак=DESCRIPTIONS[idx],фрагмент=binding.span)
        question=_data(исходная_реплика=text,вопрос=QUESTIONS[idx],предполагаемый_ответ=binding.span)
        owners,answers=self.device.option_scores(
            [(_DISPUTED_ROLE,actor),(_DISPUTED_VALUE,question)],list("ABCD"))
        return _advantage(owners,2)>=minimum and _advantage(answers,1)>=minimum

    def _source_choice(self, text, idx):
        domain = DOMAINS[idx]
        if domain not in {"name", "color", "place"} and field_evidence(text)!={domain}:
            return None
        proposals = {}
        for raw in alternatives(text, domain):
            bound = _complete_binding(text, domain, raw)
            if bound is not None:
                proposals[bound] = None
        if not proposals:
            return None
        choices = list(proposals)
        letters = list("ABCDEFG"[:len(choices) + 1])
        options = dict(zip(letters, ["нет установленного ответа", *(b.span for b in choices)]))
        query = _data(реплика=text, вопрос=QUESTIONS[idx], варианты=options)
        scores, = self.device.option_scores([(_SELECT, query)], letters)
        decision = _winner(scores, 2.0)
        return choices[decision-1] if decision else None

    def _assess(self, text):
        sentence = _data(реплика=text)
        act_evidence = _data(реплика=_TOPIC_INTRO.sub("", text))
        route, act = self.device.option_scores([(_ROUTE, sentence), (_ACT, act_evidence)], list("ABCDEF"))
        idx = _winner(route, 0.5)
        outside = masked_quotes(text)
        if THIRD_ALICE.search(outside) and not has_addressee(outside):
            return None
        modality = _advantage(act[:4], 0)
        route_disputed = False
        routed_color=idx==2
        direct_hue=None
        hue_verified=False
        if (modality>=4 and idx in {None,2,4,5} and _BADGE.search(outside) and not _TOKEN.search(outside)
                and has_addressee(outside)):
            direct_hue=modifier_of_badge(text)
            if idx!=2 and direct_hue and actual_hue(text,direct_hue,self.device):
                idx=2
                hue_verified=True
        if idx in {None,5} and modality>=4 and has_addressee(outside) and all(math.isfinite(s) for s in route):
            hints=field_evidence(outside)
            runner=max(range(5),key=route.__getitem__)
            if hints=={DOMAINS[runner]} and max(route)-route[runner]<=8:
                idx=runner
                route_disputed=True
        if idx is None or idx == 5 or modality <= -5.0:
            return None
        domain = DOMAINS[idx]
        holder_disputed=_foreign_holder(text,domain)
        holder_appeal=_holder_appeal(outside,domain,modality,_advantage(route,idx)) if holder_disputed else False
        if (holder_disputed and not holder_appeal
                or domain == "fact" and _BADGE.search(text) and not _TOKEN.search(text)
                or domain == "color" and _TOKEN.search(text) and not _BADGE.search(text)):
            return None
        rule = classify_utterance(text)
        binding = (_complete_binding(text,domain,direct_hue) if hue_verified else
                   _complete_binding(text, domain, rule.value) if rule and rule.domain == domain else None)
        if binding is None:
            request = _data(реплика=text, вопрос=QUESTIONS[idx])
            raw = self.device.generate(_EXTRACT, request, max_new_tokens=48)
            binding = _complete_binding(text, domain, raw)
            if binding is None:
                # A single literal label is also an exact, auditable proposal.
                # The independent ownership and textual entailment checks still
                # decide whether that label is the current property value.
                literals = [next(g for g in match.groups() if g is not None)
                            for match in _QUOTED.finditer(text)]
                if len(literals) == 1:
                    binding = _binding(text, domain, literals[0])
        if (domain=="color" and direct_hue and (binding is None or binding.span!=direct_hue)
                and actual_hue(text,direct_hue,self.device,field_supported=routed_color)):
            binding=_complete_binding(text,domain,direct_hue)
            hue_verified=binding is not None
        selected_alternative = binding is None
        if selected_alternative:
            binding = self._source_choice(text, idx)
        if binding is None:
            return None
        outside = _QUOTED.sub(" ", text)
        withheld = _UNDISCLOSED.search(outside)
        if withheld and not _CURRENT.search(outside, withheld.end()):
            return None
        if _OLD_STATE.search(outside) and not _CURRENT.search(outside):
            present = any(p.tag.POS == "VERB" and p.tag.tense == "pres"
                          for word in _WORD.findall(outside) for p in _parses(word)[:1])
            if not present:
                return None
        syntax = [part for part in SYNTACTIC.split(text) if binding.span.casefold() in part.casefold()]
        local_foreign=bool(syntax) and all(_foreign_holder(part,domain) for part in syntax)
        if local_foreign and not holder_appeal:
            holder_appeal=any(_holder_appeal(part,domain,modality,_advantage(route,idx)) for part in syntax)
        if invalid_argument(text, domain, binding.span) or local_foreign and not holder_appeal:
            return None
        clauses = _local_clauses(text, binding.span)
        if (_reference_only(text, binding.span)
                or clauses and all(_unsupported_clause(clause,domain,binding,dispute_holder=holder_appeal) for clause in clauses)):
            return None
        focus = {}
        if len(clauses) == 1 and clauses[0].rstrip(".!?") != text.rstrip(".!?"):
            focus["source_clause"] = clauses[0]
        owner = _data(реплика=text, признак=NEUTRAL_FIELDS[idx], фрагмент=binding.span, **focus)
        evidence = _data(original_utterance=text, proposed_record=CLAIMS[idx].format(value=binding.value),
                         source_span=binding.span, **focus)
        entailment_prompt = _REVERSE
        role, entailment = self.device.option_scores([(_HOLDER, owner), (entailment_prompt, evidence)], list("ABCD"))
        owner_margin = _advantage(role, 1)
        entailment_margin = _advantage(entailment, 0)
        # When two people explicitly contrast their own states, the full-source
        # relation judge may attach Alice's value to the first-person predicate.
        # Independently re-read the exact, self-contained second-person clause.
        if (modality >= 6 and owner_margin >= 6 and -6 <= entailment_margin < 1
                and focus and re.search(r"\b(?:я|мне|мой|моя|мо[её])\b", text, re.I)
                and re.search(r"[,;]\s*(?:а|но)\s+", text, re.I)
                and re.search(r"\b(?:ты|вы)\b", clauses[0], re.I)):
            local = clauses[0]
            local_owner = _data(реплика=local, признак=NEUTRAL_FIELDS[idx], фрагмент=binding.span)
            local_relation = _data(original_utterance=local,
                                   proposed_record=CLAIMS[idx].format(value=binding.value),
                                   source_span=binding.span)
            local_role, local_entailment = self.device.option_scores(
                [(_HOLDER, local_owner), (_REVERSE, local_relation)], list("ABCD"))
            if _advantage(local_role, 1) >= 4 and _advantage(local_entailment, 0) >= 4:
                entailment_margin = _advantage(local_entailment, 0)
        # A separately checked argument relation can resolve lexical ambiguity
        # in the relation model (especially for food words with homonyms).
        explicit_preference = (domain == "preference" and modality >= 2 and owner_margin >= 3
                               and any(preference_relation(clause, binding.span) for clause in clauses))
        explicit_name = (domain == "name" and not selected_alternative and modality >= 6 and owner_margin >= 6
                         and name_relation(text, binding.span))
        minimum_combined = 6.0 if modality >= 1.0 else 10.0
        explicit_contrast=(modality>=6 and owner_margin>=3 and _advantage(route,idx)>=6
                           and contrast_predicate(text,domain,binding.span))
        explicit_hue=(hue_verified and binding.span==direct_hue and owner_margin>=2 and modality>=6)
        usual = (explicit_preference or explicit_name or explicit_contrast or explicit_hue or
                 min(owner_margin,entailment_margin)>=1 and owner_margin+entailment_margin>=minimum_combined)
        if route_disputed or holder_appeal or not usual:
            typed=field_evidence(outside)
            determined=(typed=={domain} or not typed and not route_disputed and not holder_appeal
                        and owner_margin>=6 and _advantage(route,idx)>=6)
            strong_independent = (modality>=4 and max(owner_margin,entailment_margin)>=6
                                  and min(owner_margin,entailment_margin)>=-16 and has_addressee(outside)
                                  and (owner_margin>=1 or owned_witness(outside,domain))
                                  and determined)
            minimum=(2 if route_disputed and min(owner_margin,entailment_margin)>=6
                     and not holder_appeal and owned_witness(outside,domain) else 4)
            if not strong_independent or not self._dispute(text,idx,binding,minimum=minimum):
                return None
        if self._has_reservation(text, domain, binding):
            return None
        return Candidate(domain, binding)
