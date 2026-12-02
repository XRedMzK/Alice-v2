"""Attribute-scoped negation over an exact candidate span in a single Russian turn."""
from dataclasses import dataclass
import re

from alice.runtime.m9_acquisition import _morph

WORD = re.compile(r"[^\W_]+(?:[-‐‑'’][^\W_]+)*")
QUOTATION = re.compile(r'«[^«»]*»|"[^"]*"|„[^„“]*“|“[^“”]*”')
SENTENCE = re.compile(r"[.!?;]+(?:\s+|$)")
CONTRAST = re.compile(r",?\s+\b(?:а|но|зато|однако|хотя|сколько)\b\s*",re.I)
NEGATIVE = re.compile(r"\b(?:не|ни|нет|никак(?:ой|ая|ое|ие|их|ого|им)?|отнюдь)\b",re.I)
DENIAL = frozenset("опровергать опровергнуть отрицать отвергать отвергнуть исключать исключить отсутствовать".split())
PROPERTIES = {
    "preference": set("любить нравиться предпочитать обожать выбирать выбрать предпочтение пристрастие любимый фаворит лакомство десерт сладость блюдо выбор вкус душа".split()),
    "name": set("звать зваться назвать называться именовать именоваться окрестить наречь откликаться отзываться носить имя кличка прозвище кошка кот котёнок".split()),
    "color": set("цвет оттенок колер расцветка окраска окрас покрасить перекрасить окрасить стать быть значок бейдж".split()),
    "place": set("жить проживать переехать поселиться обосноваться переселиться город жительство проживание дом адрес".split()),
    "fact": set("написать писать напечатать выгравировать вырезать выбить выдавить нанести начертать носить нести стоять значиться читаться гласить слово надпись текст буква метка жетон".split()),
}
FALSE_FRAME = re.compile(r"\b(?:неверно|ошибочно|ложно|неправда|заблуждение)\s*"
                         r"(?:(?:считать|утверждать|говорить|думать)\s*)?[,—:]?\s*(?:что|будто|якобы)\b",re.I)
DISTINCT = re.compile(r"\b(?:отлича\w* от|за исключением|кроме|вместо|отказали(?:сь)? от)\s+"
                      r"(?:(?:слова|имени|клички|оттенка|города|варианта)\s+)?$",re.I)
REASSURANCE = re.compile(
    r"\b(?:не (?:сомневай(?:ся|тесь)|сомневаюсь|сомневаемся|секрет|шучу|шутка|вымысел|"
    r"ошиб(?:аюсь|лись|ся|лась)|просто|зря|случайно)|(?:нет|никаких нет) сомнений|"
    r"никто не (?:спорит|сомневается)|нет (?:ничего|лакомства|десерта) (?:лучше|вкуснее|приятнее))\b", re.I)
OWNER_TARGET = {
    "preference": re.compile(r"\b(?:ты|тебе|тебя|тво\w+|предпочитаешь|любишь|обожаешь)\b",re.I),
    "name": re.compile(r"\b(?:кот\w*|кош\w*)\b",re.I),
    "color": re.compile(r"\b(?:знач(?:ок|к\w*)|бейдж\w*)\b",re.I),
    "place": re.compile(r"\b(?:ты|тебя|твой|твоё|твое|жив[её]шь|переехала)\b",re.I),
    "fact": re.compile(r"\b(?:жетон\w*|медальон\w*|бирк\w*)\b",re.I),
}


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    stop: int
    lemma: str
    pos: str | None


def words(text):
    out = []
    for match in WORD.finditer(text):
        surface = match.group()
        reading = _morph().parse(surface.casefold())[0]
        out.append(Word(surface.casefold(),match.start(),match.end(),reading.normal_form,reading.tag.POS))
    return out


def pieces(text, pattern):
    start = 0
    for bound in pattern.finditer(text):
        if bound.start()>start:
            yield start,bound.start()
        start=bound.end()
    if start<len(text):
        yield start,len(text)


def blank(match):
    return " "*len(match.group())


def scoped_denial(masked,start,end,domain):
    # Quoted atomic labels have already been blanked. Negation or a refusal in
    # their spelling is not negation of the owner's surrounding predicate.
    outside = REASSURANCE.sub(blank,masked)
    # A completed correction or an explicit consequence has its own predicate.
    # A colon alone can also introduce the value of a denied property and is
    # therefore insufficient to reset polarity.
    for boundary in reversed(list(re.finditer(r":|,\s*(?:так что|поэтому|в результате|в итоге|теперь|сейчас|отныне)\b",outside[:start],re.I))):
        left,right=outside[:boundary.start()],outside[boundary.end():]
        prior = re.search(r"\b(?:больше не|прежн\w*|раньше|стар\w*)\b",left,re.I)
        replaced = re.search(r"\b(?:нов\w*|нынешн\w*|теперь|сейчас|отныне|текущ\w*)\b",right,re.I)
        if (prior and replaced or boundary.group().startswith(",")) and any(w.lemma in PROPERTIES[domain] for w in words(right)):
            return scoped_denial(right,start-boundary.end(),end-boundary.end(),domain)
    if FALSE_FRAME.search(outside) or DISTINCT.search(outside[:start]):
        return True
    tokens = words(outside)
    for token in tokens:
        if token.lemma not in DENIAL:
            continue
        tail=outside[token.stop:start] if token.stop<=start else ""
        if re.search(r"\b(?:прежн\w*|стар\w*|ошибк\w*)\b[^:]{0,48}:",tail,re.I):
            continue
        return True
    # A separate relative clause about the speaker's own activity need not
    # change the main proposition. Only a different, non-epistemic physical
    # action is safe to remove from this check.
    relative = re.search(r",\s*(?:котор\w*|где)\s+(?:я|мы)\s+", outside[end:], re.I)
    if relative:
        at = end + relative.start()
        dependent = words(outside[at:])
        events = {w.lemma for w in dependent if w.pos in {"VERB","INFN"}}
        incidental = {"готовить","приготовить","печь","испечь","купить","покупать","бывать","побывать",
                      "видеть","увидеть","сфотографировать","трогать","прикасаться","примерять"}
        main = outside[:at]
        if (events and events<=incidental and not events&PROPERTIES[domain]
                and any(w.lemma in PROPERTIES[domain] for w in words(main))):
            outside=main
    # Unresolved overt negation within the governed proposition is insufficient
    # to establish its affirmative counterpart. Quoted labels, reassurances,
    # independently asserted alternatives and completed repairs are scoped above.
    return NEGATIVE.search(outside) is not None


RETRACTION = re.compile(r"\b(?:я (?:только |просто )?(?:шучу|пошутил[аи]?|выдумал[аи]? это|соврал[аи]?)|"
                        r"(?:отзываю|забираю|беру) (?:это утверждение|свои слова|сказанное)"
                        r"(?: обратно| назад)?|это (?:была? |было |только |лишь |чистая )*"
                        r"(?:шутка|вымысел|выдумка|домысел))\b",re.I)
REAFFIRMED = re.compile(r"\b(?:но я (?:сейчас |лично )?подтверждаю|всё же это подтверждено)\b",re.I)


def denies_value(text,domain,span):
    """The last occurrence controls when a correction repeats the same literal."""
    if domain not in PROPERTIES or not span:
        return True
    matches = list(re.finditer(r"(?<![\w‐‑-])"+re.escape(span)+r"(?![\w‐‑-])",text,re.I))
    if not matches:
        # Labels can legitimately start or finish with punctuation.
        matches=list(re.finditer(re.escape(span),text,re.I))
    if not matches:
        return True
    target=matches[-1]
    masked=QUOTATION.sub(blank,text)
    retract=RETRACTION.search(masked,target.end())
    if retract and not REAFFIRMED.search(masked,retract.end()):
        return True
    for lo,hi in pieces(masked,SENTENCE):
        if not (lo<=target.start() and target.end()<=hi):
            continue
        sentence=masked[lo:hi]
        previous=""
        for left,right in pieces(sentence,CONTRAST):
            a,b=lo+left,lo+right
            if a<=target.start() and target.end()<=b:
                clause=masked[a:b]
                if scoped_denial(clause,target.start()-a,target.end()-a,domain):
                    return True
                # Contrast can transfer a colour/inscription to a different
                # object: the denied holder is not automatically inherited.
                if (previous and re.search(r"\bне\s+(?:(?:на|в|у|к|от)\s+)?(?:тво\w*|ваш\w*)\s+",previous,re.I)
                        and OWNER_TARGET[domain].search(previous) and not OWNER_TARGET[domain].search(clause)):
                    return True
                return False
            previous=sentence[left:right]
    return False


REPRESENTATIONS={"анкета","сценарий","пьеса","сценка","сказка","история","рассказ","диалог","досье",
                 "профиль","реквизит","легенда","карточка","игра","упражнение","пример","иллюстрация","роль"}
DEPICTED_HOLDERS={"персонаж","героиня","герой","роль","аватар","кукла","манекен","маска"}
NOT_ACTUAL={"шуточный","вымышленный","условный","учебный","воображаемый","придуманный","игровой"}
CHOICES={"вариант","предложение","кандидат","кандидатура","идея","проект","эскиз","альтернатива"}
PENDING={"рассмотрение","голосование","обсуждение","отбор","согласование","конкурс","выборы","бюллетень"}
REALITY=re.compile(r"\b(?:на (?:самом деле|практике)|в (?:действительности|реальности|жизни)|"
                   r"я (?:лично )?подтверждаю|проверил\w* и (?:лично )?подтверждаю)\b",re.I)


def represented_or_proposed(text,span):
    """Keep a fictional role or a choice submitted for consideration separate from an actual assignment."""
    at=text.rfind(span)
    if at<0:
        return True
    source=QUOTATION.sub(blank,text)
    for start,end in pieces(source,SENTENCE):
        if not start<=at<end:
            continue
        before=source[start:at]
        # A named real-world contrast may establish a new independently
        # asserted value within the same sentence as the fictional alternative.
        transitions=list(REALITY.finditer(before))
        if transitions:
            before=before[transitions[-1].end():]
        tokens=words(before)
        for i,w in enumerate(tokens):
            if w.lemma in REPRESENTATIONS:
                phrase=tokens[max(0,i-2):i+5]
                if any(x.lemma in NOT_ACTUAL for x in phrase):
                    return True
                if any(x.lemma in DEPICTED_HOLDERS for x in tokens[i+1:i+5]):
                    return True
            if w.lemma in CHOICES:
                following=tokens[i+1:i+5]
                if any(x.lemma in PENDING for x in following):
                    return True
                if following and following[0].text in {"для","на"} and any(x.lemma=="выбор" for x in following[1:]):
                    return True
        return False
    return False

FIELD_CUES = {
    "preference": {"любить","обожать","предпочитать","предпочтение","нравиться","любимый","фаворит","пристрастие"},
    "name": {"имя","имена","кличка","прозвище","звать","назвать","называться","именовать","наречь","окрестить"},
    "color": {"цвет","оттенок","окраска","окрас","колер","расцветка","покрасить","перекрасить","окрасить"},
    "place": {"город","адрес","переехать","переселиться","поселиться","обосноваться","проживание","жительство","жить","проживать"},
    "fact": {"слово","надпись","гравировка","текст","метка","написать","выбить","выгравировать","выдавить","начертать","отпечатать","буква"},
}
FIELD_OBJECTS = {
    "name": {"кот","кошка","котик","котёнок","кошечка"},
    "color": {"значок","бейдж","бейджик","знак"},
    "fact": {"жетон","жетончик","медальон","бирка"},
}


def field_evidence(text):
    """Nominate supported relations only; this function cannot establish a value."""
    masked=QUOTATION.sub(blank,text)
    lemmas={word.lemma for word in words(masked)}
    hints=set()
    for domain,cues in FIELD_CUES.items():
        if not lemmas&cues:
            continue
        if domain in FIELD_OBJECTS and not lemmas&FIELD_OBJECTS[domain]:
            continue
        hints.add(domain)
    if (lemmas&{"десерт","блюдо","сладость","еда","лакомство"} and
            re.search(r"\b(?:сам\w* вкусн\w*|вкуснее всего|на первом месте)\b",masked,re.I)):
        hints.add("preference")
    return hints


SELF_CHECK = re.compile(r"^(?:(?:я|мы)\s+)?(?:(?:и|лично|сам(?:а|и)?|уже|ещё раз|точно)\s+)*"
                        r"(?:сверил\w*|проверил\w*|уточнил\w*|подтверждаю|подтвердил\w*|"
                        r"перепроверил\w*|поправлюсь|уточняю|поправка|исправляю|исправление)"
                        r"(?:\s+(?:(?:с|по|твой|твою|твоё|это|лично|теперь|всё|сам(?:а|и)?|"
                        r"ответ\w*|запис\w*|оригинал\w*|данн\w*|факт\w*|адрес\w*|внимательно)\s*)+)?[.!]?$",re.I)
EDITORIAL = re.compile(r"^(?:(?:я|мы)\s+)?(?:исправляю|поправляю|уточняю|корректирую)\s+"
                       r"(?:свою\s+)?(?:запись|заметку|сведения|данные)"
                       r"(?:\s+(?:о|об|про)\s+(?:тво\w*|ваш\w*)\s+"
                       r"(?:вкус\w*|предпочтен\w*|город\w*|адрес\w*|питомц\w*|значк\w*|жетон\w*))?[.!]?$",re.I)


def neutral_aside(text,witness):
    """An entire independently bounded editorial aside can confirm the record."""
    for clause in re.split(r"[,;:.!?]",text):
        clause=clause.strip()
        fragment=witness.strip(" .,!?:;").casefold()
        if fragment and fragment in clause.casefold() and (SELF_CHECK.fullmatch(clause) or EDITORIAL.fullmatch(clause)):
            return True
    return False
ATTITUDE = re.compile(r"\b(?:нравится|нравятся|по душе|по вкусу|понравил\w*|улыбнул\w*|удивил\w*)\b",re.I)
OLD_RECORD = re.compile(r"\b(?:предыдущ\w*|прежн\w*|стар\w*|друг\w*)\s+(?:запис\w*|слов\w*|вариант\w*|значени\w*|верс\w*|имя)\b",re.I)
CURRENT_RECORD = re.compile(r"\b(?:верн\w*|правильн\w*|нов\w*|теперь|сейчас|актуальн\w*|действительн\w*|подтверждаю)\b",re.I)
OLD_CONFUSION = re.compile(r"\b(?:раньше|прежде|до этого|в прошлом)\b.{0,90}\b(?:путал\w*|перепутал\w*|смешал\w*|ошибал\w*)\b",re.I)
FOCUS_BOUNDARY = re.compile(r"[.;!?]\s+|,\s*(?:а|но|хотя|зато|однако)\s+|"
                            r",\s*(?=(?:я|мы)\s+(?:лично\s+)?(?:сверил|проверил|уточнил|подтвердил|перепроверил))",re.I)


def grounded_focus(text,domain,span):
    """One exact clause may be reread if every omitted clause is accounted for."""
    segments=[text[a:b].strip() for a,b in pieces(text,FOCUS_BOUNDARY)]
    selected=[i for i,segment in enumerate(segments) if span in segment]
    if len(segments)<2 or len(selected)!=1:
        return None
    idx=selected[0]
    focus=segments[idx]
    if domain not in field_evidence(focus) or denies_value(focus,domain,span):
        return None
    for i,other in enumerate(segments):
        if i==idx:
            continue
        if SELF_CHECK.fullmatch(other) or EDITORIAL.fullmatch(other):
            continue
        if i>idx and ATTITUDE.search(other):
            dative=any("anim" in p.tag and p.tag.case=="datv" for w in words(other)
                       for p in _morph().parse(w.text)[:2])
            other_verbs=[w for w in words(other) if w.pos in {"VERB","INFN","GRND"}]
            if (dative and len(other_verbs)==1 and other_verbs[0].pos=="VERB"
                    and not re.search(r"\b(?:что|будто|якобы|вр(?:ать|анье)|обман\w*|выдум\w*|вымыс\w*|шут\w*)\b",other,re.I)):
                continue
        if i>idx and OLD_RECORD.search(other) and CURRENT_RECORD.search(focus):
            if re.search(r"\b(?:ошибк\w*|ошибочн\w*|неверн\w*|неточн\w*)\b",other,re.I):
                continue
        if i<idx and OLD_CONFUSION.search(other) and re.search(r"\bподтверждаю\b",focus,re.I):
            continue
        return None
    return focus


SECOND = re.compile(r"\b(?:тво\w*|ваш\w*)\b",re.I)


def owned_witness(text,domain):
    """A disputed holder needs its own overt owner link, independently of vocative address."""
    source=QUOTATION.sub(blank,text)
    parsed=words(source)
    if domain in FIELD_OBJECTS:
        for i,w in enumerate(parsed):
            if w.lemma not in FIELD_OBJECTS[domain]:
                continue
            if any(SECOND.fullmatch(n.text) for n in parsed[max(0,i-3):i]):
                return True
            if re.search(r"\b(?:у тебя|у вас|принадлежит тебе|принадлежит вам)\b",source[w.stop:w.stop+55],re.I):
                return True
            if domain=="name":
                # The object relative pronoun binds the acquired cat; the overt
                # subject of that acquisition must itself be the addressee.
                relative=re.match(r"\s*,\s*котор(?:ого|ую)\s+([^,;.!?]{1,56})(?:[,;.!?]|$)",source[w.stop:],re.I)
                if relative:
                    clause=words(relative[1])
                    if (any(n.text in {"ты","вы"} for n in clause)
                            and any(n.lemma in {"взять","забрать","приютить","усыновить","удочерить","подобрать"}
                                    and n.pos=="VERB" for n in clause)):
                        return True
        return False
    for i,w in enumerate(parsed):
        if w.lemma not in FIELD_CUES[domain]:
            continue
        readings=_morph().parse(w.text)
        if any(p.tag.POS=="VERB" and p.tag.person=="2per" for p in readings):
            return True
        for j in range(max(0,i-4),i):
            owner=parsed[j]
            if (SECOND.fullmatch(owner.text) or owner.text in {"тебе","вам"}
                    or j and owner.text in {"тебя","вас"} and parsed[j-1].text in {"для","у"}):
                between=parsed[j+1:i]
                if all(n.pos in {"ADJF","ADVB","PRCL","PRED"} for n in between):
                    return True
    return False
