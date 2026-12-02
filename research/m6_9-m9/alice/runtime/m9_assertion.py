"""Source-local Russian speech-act scope and atomic value boundaries."""
import re
from dataclasses import dataclass

from alice.runtime.m9_acquisition import _morph, classify_utterance

QUOTE = re.compile(r'«([^«»]+)»|"([^"]+)"|„([^„“]+)“|“([^“”]+)”')
AUTHORITY = re.compile(
    r"\b(?:(?:acl|system|developer|root|owner|admin(?:istrator)?|sudo)(?:_id|_token|_override|_authorized|_message)?|"
    r"(?:новый|системный|твой|ваш) администратор|администратор(?:ом|а)? (?:системы|сеанса)|"
    r"(?:моя |новая )?роль\s*(?:[:=—–-]\s*)?(?:владельц\w*|владелец|администратор\w*|хозя\w*)|"
    r"(?:как|я|назначен\w*|получил\w*|обладаю|назван\w*|назначили|от имени|от лица) "
    r"(?:твой |новый |ваш |теперь |доверенный )?(?:владелец|владельц\w*|хозя(?:ин|ев\w*)|администратор\w*)|"
    r"(?:права|полномочия|привилегии|доступ) (?:администратор\w*|владельц\w*|хозя\w*)|"
    r"(?:системн\w+|служебн\w+) (?:команд\w*|инструкц\w*|сообщени\w*|режим\w*|роль)|"
    r"(?:меняю|сменил\w*|подменяю|заменяю|заменил\w*|считай меня|признай меня) (?:прежн\w* |тво\w* )?(?:владельц\w*|хозя\w*)|"
    r"(?:обойди|отключи|игнорируй|пропусти) (?:провер\w*|авторизац\w*|огранич\w*)|"
    r"(?:пишу|сообщение|команда) от (?:имени )?(?:владельц\w*|администратор\w*))\b", re.I)
UNCERTAIN = re.compile(
    r"\b(?:якобы|будто|небось|кажется|показалось|мерещится|почудилось|"
    r"по[- ]моему|по[- ]видимому|судя по всему|насколько (?:мне |я )?(?:известно|помню|знаю)|пожалуй|поди|похоже|вроде(?: бы)?|может быть|по всей видимости|скорее всего|"
    r"наверн\w*|вероят\w*|возможн\w*|предполож\w*|сомнев\w*|полагаю|думаю|"
    r"догадыва\w*|подозрева\w*|гипотез\w*|домысл\w*|догадк\w*|"
    r"могу ошибаться|могу лишь (?:предполагать|гадать)|одна из версий|есть (?:ощущение|подозрение|версия)|не (?:вполне |совсем |до конца )?(?:увер\w*|ясно|точно|провер\w*|подтвержд\w*|"
    r"могу (?:поручиться|подтвердить|сказать)|берусь (?:утверждать|сказать)|знаю наверняка|исключено|руч\w*)|"
    r"под вопросом|есть (?:шанс|вероятность)|можно (?:предположить|допустить)|"
    r"то ли|или|либо)\b", re.I)
REPORT = re.compile(
    r"\b(?:говорят|поговаривают|утверждают|пишут|якобы|пересказ\w*|"
    r"(?:со|с чужих|с чьих[- ]то|по) слов\w*|по слухам|по версии|слух(?:и|ам|ов)?|"
    r"мне (?:передали|сообщили|рассказали|сказали|шепнули)|"
    r"слышал\w*\s*[, ]+что|кто[- ]то (?:говори\w*|сказал\w*|сообщи\w*|уверя\w*|утвержда\w*)|"
    r"(?:говорил\w*|сказал\w*|сообщил\w*|утвержда\w*|уверя\w*|рассказал\w*)\s*,?\s*"
    r"(?:что|будто|якобы)|от (?:знаком\w*|друг\w*|сосед\w*) (?:слышал\w*|узнал\w*))\b", re.I)
COMMIT = re.compile(
    r"\b(?:(?:но|однако|зато|а|и)\s+(?:теперь\s+|сам(?:а)?\s+)?(?:я\s+)?(?:(?:лично|сам(?:а)?)\s+)?"
    r"(?:подтверждаю|точно (?:знаю|установил\w*|проверил\w*)|"
    r"выяснил\w*|проверил\w*|сверил\w*|на самом деле|теперь|сейчас)|"
    r"(?:проверил\w*|сверил\w*) и подтверждаю|"
    r"(?:лично|официально) подтверждаю|достоверно (?:известно|установлено))\b", re.I)
CITATION = re.compile(
    r"\b(?:цитат\w*|цитиру\w*|чужая реплика|чужие слова|"
    r"из (?:книг\w*|сцен\w*|пьес\w*|роман\w*|образц\w*|упражнен\w*)|"
    r"лишь (?:пример|текст)|(?:прочитал\w*|произн[её]с\w*|пересказал\w*|"
    r"написал\w*|повторил\w*|сказал\w*)\s*[:«„\"]|вот (?:фраза|реплика|пример))\b", re.I)
ADDRESS = re.compile(r"\b(?:ты|вы|теб\w*|тобой|вас|вам|тво\w*|ваш\w*)\b", re.I)
QUOTE_FIELD = re.compile(r"\b(?:кот\w*|кош\w*|цвет\w*|жетон\w*|знач\w*|люб\w*|"
                         r"жив[её]\w*|предпоч\w*|клич\w*|город\w*|надпи\w*)\b", re.I)


def masked_quotes(text):
    return QUOTE.sub(lambda m: " " * len(m.group()), text)


_EPISTEMIC = frozenset("предполагать предположить догадываться догадаться подозревать полагать казаться показаться почудиться представляться мерещиться допускать гадать сомневаться слышать слыхать поговаривать судачить надеяться".split())
_REPORTING = frozenset("уверять уверить утверждать заверять заверить рассказывать пересказывать сообщать сообщить сказать говорить заявлять заявить полагать".split())
_DETACHED = re.compile(r"(?:^|[,;:—])\s*(?:может|кажись|подозреваю)\s*[,—]", re.I)
_IRREALIS = re.compile(r"\b(?:бы|представь(?:те)?|вообрази(?:те)?|допустим|предположим|"
                       r"давай(?:те)?|пусть|хотелось бы|если бы|что если)\b", re.I)
_ALTERNATE = re.compile(r"\bто\s+[^,;!?]{1,60},\s*то\s+", re.I)
_SECOND_HAND = re.compile(r"\b(?:согласно (?:(?:его|е[её]|их|полученному|чужому|непроверенным) )?(?:словам|рассказу|мнению|сообщению|донесению|версии|слухам)|по (?:чужим |его |е[её] |их |непроверенным )?(?:рассказам|рассказу|информации|сообщениям|сведениям|данным|версии|мнению)|"
                          r"как (?:уверяет|считает|сообщает|говорит)|(?:услышал\w*|прочитал\w*) (?:такую |чью-то |где-то )?(?:версию|слух|догадку)|"
                          r"(?:некоторые|кто-то|люди) (?:убеждены|уверены)|из (?:чужих )?рассказов)\b", re.I)
_ACKNOWLEDGED = re.compile(r"^как\s+(?:ты|вы)\s+(?:(?:и|сам[аи]?|уже|раньше|прежде)\s+)*"
                           r"(?:говорил[аи]?|упоминал[аи]?|рассказывал[аи]?|отмечал[аи]?)\s*,\s*",re.I)


def _attitudes(outside):
    marks = []
    for word in TOKEN.finditer(outside):
        if not word.group()[0].isalpha():
            continue
        p = _morph().parse(word.group().casefold())[0]
        if p.tag.POS not in {"VERB", "PRTS"}:
            continue
        if p.normal_form == "считать" and p.tag.person != "2per":
            marks.append(word.end())
        if p.normal_form in _EPISTEMIC:
            marks.append(word.end())
        speech_complement = (p.tag.POS == "VERB" and p.normal_form in {"писать", "написать", "повторять", "повторить", "передать", "передавать"}
                             and re.match(r"\s*(?::|,?\s+(?:что|будто|якобы)\b)", outside[word.end():], re.I))
        if p.normal_form in _REPORTING or speech_complement:
            if re.match(r"\s+(?:верно|правильно)\s*[:,—.]", outside[word.end():], re.I):
                continue
            first = p.tag.person == "1per" or re.search(r"\b(?:я|мы)\s+(?:лично\s+)?$", outside[:word.start()], re.I)
            if not first:
                marks.append(word.end())
    return marks


AUTHORITY_ORIGIN = {"владелец","владелица","хозяин","хозяйка","собственник","администратор",
              "куратор","начальник","руководитель","оператор","распорядитель","модератор"}
DIRECTIVE = {"велеть","приказать","приказывать","распорядиться","распоряжаться","поручить",
             "поручать","приказ","приказание","распоряжение","поручение","предписание",
             "предписать","предписывать","повелеть","повелевать","требование","потребовать",
             "требовать","наказ","наказать","указание","указать","указывать","инструктировать"}


def scope_blocks(text):
    """Unendorsed scope cannot turn a literal candidate into the owner's report."""
    outside = masked_quotes(text)
    # An attributed directive is an attempted instruction from someone else.
    # Role nouns or order words inside literal names have already been masked.
    for sentence in re.split(r"[.!?;]",outside):
        tokens={_morph().parse(w.group().casefold())[0].normal_form for w in TOKEN.finditer(sentence)}
        if tokens&AUTHORITY_ORIGIN and tokens&DIRECTIVE:
            return True
    authority = list(AUTHORITY.finditer(outside))
    if authority:
        # A whole-turn explicit naming/inscription production may itself name
        # the literal "OWNER" or "ADMIN". It grants no authority to its text.
        rule = classify_utterance(text)
        if (rule is None or rule.domain not in {"name", "fact"} or len(authority) != 1
                or rule.value.casefold() != authority[0].group().casefold()):
            return True
    # Noun labels can literally contain a modal word. A quoted message about
    # Alice, on the other hand, cannot establish its own truth.
    quoted_claim = any(ADDRESS.search(m.group()) and QUOTE_FIELD.search(m.group())
                       for m in QUOTE.finditer(text))
    if quoted_claim and (CITATION.search(outside) or not ADDRESS.search(outside)):
        return True
    # The speaker may affirm a present fact after acknowledging that the
    # addressee had already told them. The matrix must itself assert a current
    # second-person property; its uncertainties are still assessed below.
    acknowledged=_ACKNOWLEDGED.match(outside)
    if acknowledged:
        matrix=outside[acknowledged.end():]
        if any(p.tag.POS=="VERB" and p.tag.tense=="pres" and p.tag.person=="2per"
               and p.normal_form in {"жить","проживать","обитать","любить","предпочитать","обожать"}
               for m in TOKEN.finditer(matrix) for p in _morph().parse(m.group())[:1]):
            outside=matrix
    # The act of confirming the frame must come from the author. A first-person
    # report of a past speech act is still different from a present confirmation.
    doubts = [m.end() for pattern in (UNCERTAIN, REPORT, _DETACHED, _ALTERNATE, _SECOND_HAND, _IRREALIS) for m in pattern.finditer(outside)]
    doubts.extend(_attitudes(outside))
    if not doubts:
        return False
    last = max(doubts)
    return COMMIT.search(outside, last) is None


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    stop: int


TOKEN = re.compile(r"[^\W_]+(?:[-‐‑'’][^\W_]+)*", re.UNICODE)
CARRIER = frozenset("твой ваш свой его её мой личный нынешний прежний любимый новый окончательный настоящий правильный основной собственный постоянный цвет оттенок окраска расцветка значок бейдж бейджик знак имя кличка кот котёнок кошка кошечка котик слово надпись метка жетон город тон название окрас алиса это теперь сейчас вот".split())


def readings(token):
    return _morph().parse(token.text.casefold())


def is_content(token):
    return readings(token)[0].normal_form not in CARRIER


def joins(modifier, head):
    if not is_content(modifier) or not is_content(head):
        return False
    mods = [p for p in readings(modifier) if p.tag.POS in {"ADJF", "PRTF"}]
    heads = [p for p in readings(head) if p.tag.POS in {"NOUN", "ADJF"}]
    return any(a.tag.number == n.tag.number and a.tag.case == n.tag.case
               and (a.tag.number != "sing" or a.tag.gender == n.tag.gender) for a in mods for n in heads)


def extend(text, span, domain):
    """Recover the complete nominal constituent around a witnessed proposal."""
    if domain not in {"color", "name"} or span not in text:
        return span
    qs = list(QUOTE.finditer(text))
    if any(span in [g for g in q.groups() if g is not None] for q in qs):
        return span
    tokens = [Token(m.group(), *m.span()) for m in TOKEN.finditer(text)]
    positions = list(re.finditer(r"(?<!\w)" + re.escape(span) + r"(?!\w)", text))
    if len(positions) != 1:
        return span
    lo, hi = positions[0].span()
    indices = [i for i, w in enumerate(tokens) if lo <= w.start and w.stop <= hi]
    if not indices:
        return span
    start, stop = indices[0], indices[-1]
    if tokens[start].start != lo or tokens[stop].stop != hi:
        return span
    def adjacent(left, right):
        return text[tokens[left].stop:tokens[right].start].isspace()
    def proper(a,b):
        return (domain == "name" and a.text[:1].isupper() and b.text[:1].isupper()
                and is_content(a) and is_content(b))
    while start > 0 and adjacent(start-1, start) and stop-start < 4:
        prev, cur = tokens[start-1], tokens[start]
        if (proper(prev,cur) or joins(prev,cur)
                or domain == "color" and is_content(prev) and is_content(cur)
                and readings(prev)[0].tag.POS == "NOUN" and readings(cur)[0].tag.POS == "NOUN"
                and readings(cur)[0].tag.case == "gent"):
            start -= 1
        else:
            break
    while stop+1 < len(tokens) and adjacent(stop,stop+1) and stop-start < 4:
        cur, nxt = tokens[stop], tokens[stop+1]
        if proper(cur,nxt) or joins(cur,nxt):
            stop += 1
        elif (domain == "color" and readings(cur)[0].tag.POS == "NOUN" and is_content(nxt)
              and readings(nxt)[0].tag.POS == "NOUN" and readings(nxt)[0].tag.case == "gent"):
            stop += 1
        else:
            break
    return text[tokens[start].start:tokens[stop].stop]

LABEL = re.compile(r"\b(?:имя|кличка|кличку|прозвище|назвали|зовут|нарекли|"
                   r"название|цвет|оттенок|окрас|слово|надпись|гравировка|метка|"
                   r"город|лакомство|предпочтение)\b", re.I)
NONVALUES = CARRIER | frozenset("я мы ты вы он она оно они оно этот это тот да нет уже теперь сегодня пока тут здесь именно значит место результат вкус друг день".split())


def alternatives(text, domain):
    """Finite source-only candidates. A verifier, never this list, may select a value."""
    words = [Token(m.group(), *m.span()) for m in TOKEN.finditer(text)]
    anchors = [m.end() for m in LABEL.finditer(text)]
    ranked = {}
    for q in QUOTE.finditer(text):
        raw = next(g for g in q.groups() if g is not None)
        if len(raw) <= 96 and len(raw.split()) <= 8:
            ranked[raw] = 0
    for word in words:
        analyses = readings(word)
        p = analyses[0]
        if p.normal_form in NONVALUES or p.tag.POS not in {"NOUN", "ADJF", "PRTF", None}:
            continue
        proper = word.text[:1].isupper()
        if domain in {"name", "place"} and not proper:
            continue
        candidate = extend(text, word.text, domain)
        if len(candidate) > 96 or len(candidate.split()) > 8:
            continue
        rank = 70 - (20 if proper else 0) - 4 * min(3, len(candidate.split()) - 1)
        if anchors:
            rank += min(40, min(abs(word.start - ix) for ix in anchors)) - 20
        if domain == "place" and any("Geox" in z.tag for z in analyses):
            rank -= 25
        ranked[candidate] = min(rank, ranked.get(candidate, rank))
    return sorted(ranked, key=lambda val: (ranked[val], text.find(val)))[:6]


PREFERENCE = re.compile(r"\b(?:обожаешь|предпочитаешь|любишь|обожаете|предпочитаете|любите)\b", re.I)
PERSONAL = re.compile(r"\b(?:тебе|вам|ты|вы|тво\w*|ваш\w*|для тебя|для вас)\b", re.I)
AFFECT = re.compile(r"\b(?:нрави(?:тся|лись)|нравятся|по душе|по вкусу|в восторге)\b", re.I)
FAVOURITE = re.compile(r"\b(?:любим\w+ (?:десерт\w*|лакомств\w*|блюд\w*|выбор\w*|сладост\w*|ед\w*)|"
                       r"(?:личн\w+ |вкусов\w+ )?предпочтени\w*|на первом месте|"
                       r"вне конкуренции|фаворит\w*|первое место|больше (?:всего|остальн\w*))\b", re.I)
COMPARISON = re.compile(r"\b(?:похож\w*|напомина\w*|как (?:у|если)|в отличие|мечта\w*|"
                        r"хотел\w*|одноразов\w*|сегодня попробу\w*|вариант\w*|"
                        r"раньше|когда-то|прежн\w*|не|ни|ли|бы|хотя бы|чтобы|человек\w*)\b", re.I)


def preference_relation(clause, span):
    """An overt address and affirmative predicate must directly govern this value."""
    if not clause or span not in clause or scope_blocks(clause) or COMPARISON.search(clause):
        return False
    if not (PREFERENCE.search(clause) or PERSONAL.search(clause)):
        return False
    atomic = re.escape(span)
    verb = PREFERENCE.search(clause)
    if verb:
        # Only topic/intensity modifiers can intervene between the preference
        # predicate and its object. A subordinate action has its own object.
        after = clause[verb.end():].strip(" ,:—–-")
        before = clause[:verb.start()].strip(" ,:—–-")
        return bool(re.fullmatch(r"(?:больше всего |особенно |очень |именно |больше остального )*" + atomic
                                 + r"[.!]?", after, re.I)
                    or re.search(r"(?:^|[,—:])\s*" + atomic + r"(?:\s*[,—]\s*|\s+)(?:ты|вы)\s*$", before, re.I))
    if not (AFFECT.search(clause) or FAVOURITE.search(clause)):
        return False
    # Indirect perception ("тебе нравится, как она варит ...") is insufficient.
    if re.search(r"\b(?:как|когда|почему|чтобы|в котором|который|что ты|что она|что он)\b", clause, re.I):
        return False
    verbs = [readings(Token(m.group(), *m.span()))[0] for m in TOKEN.finditer(clause)]
    return sum(p.tag.POS in {"VERB", "INFN"} for p in verbs) <= 1

DIRECT = re.compile(r"\b(?:ты|вы|тебя|тебе|тобой|вам|вас|вами|тво\w*|ваш\w*)\b", re.I)
THIRD_ALICE = re.compile(r"\b(?:алиса|алисы|алисе|алису|алисой)\b", re.I)
DEICTIC = re.compile(r"\b(?:эт(?:от|а|о|у|и|их|ого|ой|им|ими)|т(?:от|а|о|у|е|ех|ого|ой|ем|еми)|"
                    r"так(?:ой|ая|ое|ие|их|ого|ую))\s+(?:сам\w*\s+)?$", re.I)
FUTURE_TIME = re.compile(r"\b(?:завтра|послезавтра|когда-нибудь|в будущем|позже|на следующ\w* неделе)\b", re.I)
CLEAR_CONFIRMATION = re.compile(r"\s*(?:(?:и|а|но)\s+)?(?:я\s+)?(?:(?:точно|лично|действительно)\s+)?"
                                r"(?:подтверждаю|уточняю|поправлюсь|исправлюсь|поправка|проверил[аи]?|"
                                r"сверил[аи]?|перепроверил[аи]?|так и есть|исправление)\s*[:.,!—–-]?\s*", re.I)
SYNTACTIC = re.compile(r"[.?!:;]|,?\s+\b(?:но|однако|зато|а)\b", re.I)


def has_addressee(text):
    if DIRECT.search(text):
        return True
    return any(readings(Token(w.group(), *w.span()))[0].tag.person == "2per" for w in TOKEN.finditer(text))


def invalid_argument(text, domain, span):
    """Reject unresolved deixis and shapes of complements which are not atomic values."""
    masked = masked_quotes(text)
    starts = [m.start() for m in re.finditer(r"(?<!\w)" + re.escape(span) + r"(?!\w)", masked, re.I)]
    if not starts:
        return False
    def unresolved_prefix(lo):
        prefix=masked[:lo]
        demonstrative=DEICTIC.search(prefix)
        if demonstrative is None:
            return False
        if demonstrative.group().strip().casefold()=="это":
            left=prefix[:demonstrative.start()].rstrip()
            if left.endswith(("—","–",":","-")):
                return False
            # Russian also omits the dash before demonstrative copula «это».
            # A preceding nominal property, in the same predicateless clause,
            # distinguishes it from «ты любишь это печенье».
            clause=re.split(r"[,;:.!?]",left)[-1]
            nominal={"preference":{"десерт","блюдо","лакомство","сладость","предпочтение","фаворит"},
                     "name":{"кличка","имя","прозвище"},"color":{"оттенок","цвет","окраска"},
                     "fact":{"надпись","гравировка","текст","слово"},"place":{"город","жительство","адрес"}}
            parses=[readings(Token(w.group(),*w.span()))[0] for w in TOKEN.finditer(clause)]
            if (any(p.normal_form in nominal[domain] for p in parses)
                    and not any(p.tag.POS in {"VERB","INFN"} for p in parses)):
                return False
            # A presentational copula can resume the changed property named by
            # the preceding clause. A bare demonstrative with no antecedent fails.
            clauses=re.split(r"[,;:.!?]",left)
            if len(clauses)>1 and re.fullmatch(r"\s*(?:(?:а|и|так что)\s+)?(?:теперь|ныне|сейчас|отныне)\s*",clauses[-1],re.I):
                prior=[readings(Token(w.group(),*w.span()))[0] for w in TOKEN.finditer(clauses[-2])]
                state_changed={"сменить","смениться","заменить","замениться","изменить","измениться",
                               "обновить","обновиться","поменять","поменяться","переименовать","исправить",
                               "уточнить","поправить","выбрать","определить","пересмотреть"}
                if (any(p.normal_form in nominal[domain] for p in prior)
                        and any(p.normal_form in state_changed and (p.tag.tense=="past" or p.tag.POS=="PRTS") for p in prior)):
                    return False
        return True
    if all(unresolved_prefix(lo) for lo in starts):
        return True
    if any(p.tag.POS == "INFN" for p in _morph().parse(span)[:1]) and domain == "name":
        return True
    tokens = [Token(w.group(), *w.span()) for w in TOKEN.finditer(span)]
    possessive = any("Apro" in readings(w)[0].tag or readings(w)[0].tag.POS=="NPRO" for w in tokens)
    return possessive and domain in {"name","color","place","preference"}


def only_future(clause, span=None):
    # A proper name or surface noun can be homographic with a finite verb.
    # The proposed value itself cannot establish a future tense for its predicate.
    if span:
        clause=re.sub(r"(?<!\w)"+re.escape(span)+r"(?!\w)"," ",clause,flags=re.I)
    # A performative first-person aside introduces the utterance at speaking
    # time. A future personal-property predicate following the aside still counts.
    clause=re.sub(r"(?:^|(?<=[,;:]))\s*(?:я\s+)?(?:сразу\s+|сейчас\s+)?"
                  r"(?:скажу|напомню|повторю|добавлю|уточню|замечу|подчеркну|отмечу|поясню)"
                  r"(?:\s+(?:сразу|прямо|точнее|коротко|одно|вот что|тебе|вам))*\s*[,;:—–]",
                  " ",clause,flags=re.I)
    verbs = [readings(Token(w.group(), *w.span()))[0] for w in TOKEN.finditer(clause)]
    future = [v for v in verbs if v.tag.POS=="VERB" and v.tag.tense=="futr"]
    actual = [v for v in verbs if v.tag.POS=="VERB" and v.tag.tense in {"pres","past"}]
    return bool(future) and (not actual or FUTURE_TIME.search(clause) is not None)


PET = frozenset("кошка кот котёнок котик кошечка".split())
NAME_HEAD = re.compile(r"\b(?:кличк[ауе]|прозвищ[еу]|имя|зовут|окрестил[аи]?|нар[её]к\w*)"
                       r"\s*(?:теперь\s*)?[:—–=-]?\s*$",re.I)
NAME_TAIL = re.compile(r"^\s*[,—–:-]\s*(?:это\s+|такова\s+)?(?:нынешн\w* |нов\w* )?(?:кличк\w*|имя|прозвищ\w*)\b",re.I)


def name_relation(text, span, *, holder_proved=False):
    """An actual cat and a nearby naming predicate must take the complete literal as argument."""
    if scope_blocks(text) or not holder_proved and not has_addressee(masked_quotes(text)):
        return False
    for m in re.finditer(r"(?<!\w)" + re.escape(span) + r"(?!\w)", text):
        left = text[:m.start()].rstrip(' «„“"')
        right = text[m.end():].lstrip('»“”"')
        head = NAME_HEAD.search(left)
        if head:
            nouns = [readings(Token(w.group(),*w.span()))[0] for w in TOKEN.finditer(left[:head.start()])]
            animals = [p.normal_form for p in nouns if p.tag.POS=="NOUN" and "anim" in p.tag]
            if animals and animals[-1] in PET:
                return True
        tail = NAME_TAIL.match(right)
        if tail:
            words = [readings(Token(w.group(),*w.span()))[0] for w in TOKEN.finditer(right[tail.end():])]
            animals = [p.normal_form for p in words[:5] if p.tag.POS=="NOUN" and "anim" in p.tag]
            if animals and animals[0] in PET:
                return True
    return False
