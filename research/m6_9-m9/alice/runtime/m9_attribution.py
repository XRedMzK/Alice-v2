"""Read the concrete bearer of a source value before comparing it to a memory field."""
from dataclasses import dataclass
import json
import math
import re

from alice.runtime.m9_acquisition import _COLORS, _morph

if __package__:
    from .m9_assertion import has_addressee, masked_quotes
    from .m9_polarity import FIELD_OBJECTS, owned_witness
else:
    from m9_assertion import has_addressee, masked_quotes
    from m9_polarity import FIELD_OBJECTS, owned_witness

TOKEN = re.compile(r"[^\W_]+(?:[-‐‑'’][^\W_]+)*")
CARRIERS = {
    "color": {"цвет","оттенок","тон","окраска","расцветка","окрас","колер","палитра","название"},
    "name": {"имя","кличка","прозвище","название"},
    "fact": {"надпись","слово","фраза","буква","строка","текст","метка","гравировка","название"},
}
NON_ENTITIES = {"алиса","раз","дело","суть","итог","поправка","уточнение","исправление","ошибка","очередь",
                "день","неделя","год","время","вчера","сегодня","пора","результат","момент"}
MENTAL = {"представлять","воображать","сочинить","сочинять","придумать","придумывать","вообразить"}
PROPOSING = {"предложить","предлагать","предложение","предписать","предписывать","предписание","должный",
             "обязанность","обязанный","инструкция","поручить","планировать","проектировать"}
TRANSFER = {"подарить","отдать","передать","продать","вернуть","возвратить","уступить"}
NARRATED = {"представлять","воображать","сочинять","придумать","придумывать","вообразить"}
FUTURE_ACTION = {"дать","назвать","носить","нести","написать","выгравировать","покрасить","перекрасить","стать",
                 "вписать","нанести","написать","назваться","выбить","заменить"}
RESIDENCE={"жить","проживать","обитать","поселиться","переехать","обосноваться","переселиться",
           "селиться","житель","местожительство","жительство","проживание","дом","адрес"}
OTHER_PLACE={"работать","учиться","родиться","путешествовать","отдыхать","лечиться","гостить",
             "приезжать","приехать","съездить","ездить","ехать","уезжать","улететь","летать",
             "пригласить","приглашать","гастролировать","командировать","продавать","учиться"}
QUESTION = {
    "color":"Какой конкретный предмет сам окрашен или имеет приведённый оттенок?",
    "name":"Какое именно животное или лицо называется приведённым именем?",
    "fact":"На какой конкретной физической поверхности непосредственно расположены приведённые слова?",
}
BEARER = (
    "По предложению и дословному значению определи конкретный носитель свойства. Варианты содержат слова "
    "из исходного текста, иногда в косвенном падеже. Владелец, содержимое, соседний предмет, держатель "
    "и сам носитель различаются. В конструкции «на двери матовая ручка» матовая именно ручка; "
    "«дверь с ручкой матовая» описывает дверь. В «надпись на ящике с книгой» буквы на ящике. "
    "В «Вера видела Иру» Ира — увиденное лицо. Выбери слово, которое прямо отвечает на вопрос. "
    "Если однозначного ответа среди данных слов нет, выбери A. Ответь одной буквой."
)
STATUS = (
    "Ты анализируешь русскую речь. Пользователь разговаривает с собеседницей. Для приведённого значения "
    "сначала установи, кому сейчас принадлежит описываемая вещь, затем отдели совершившийся факт от "
    "предложения, проекта, предписания, мысленного образа и рассказа о чужом. Передача кому-то вещи "
    "меняет её хозяина. Просьба запомнить уже действительный факт сама по себе факт не отменяет. "
    "A = речь лишь об идее, плане, чужой версии, обязанности, пожелании, воображаемом или прежнем значении. "
    "B = указан действующий, подтверждённый факт об адресате или принадлежащей ей вещи. "
    "C = это вещь говорящего или другого лица, в том числе нового владельца после передачи. "
    "D = определить актуальность или владельца по источнику нельзя. Ответь одной буквой."
)
QUALIFIER = (
    "Разбери дословное прилагательное в указанной фразе как реальное свойство определяемого им предмета. "
    "A = его размер, материя, фактура, назначение, форма, оценка или принадлежность. "
    "B = слово здесь непосредственно обозначает именно цвет или оттенок поверхности указанного предмета. "
    "C = слово определяет другой предмет, это буквенная надпись, изображённый объект либо заголовок. "
    "D = описание условно или вовсе неизвестно. Ответь буквой."
)
_PROPERTY_TRANSFER = re.compile(r"\b(?:у\s+(?:тебя|вас)|тво\w*|ваш\w*)\b",re.I)
_OWNED_SURFACE = re.compile(r"\bна\s+(?:сам(?:ом|у|ой)?\s+)?(?:тво\w+|ваш\w*)\s+"
                            r"(?:сам(?:ом|у|ой)?\s+)?(?:жетон\w*|медальон\w*|бирк\w*)\b",re.I)
_WRITING_ACTION = {"нанести","выбить","начертать","написать","вырезать","напечатать","высечь","выгравировать"}


def modifier_of_badge(text):
    """Return the exact agreeing predicate or adjective of a uniquely identified badge."""
    source=masked_quotes(text)
    if not _PROPERTY_TRANSFER.search(source):
        return None
    terms=list(TOKEN.finditer(source))
    analyses=[_morph().parse(t.group().casefold()) for t in terms]
    badges=[i for i,readings in enumerate(analyses) if readings[0].normal_form in FIELD_OBJECTS["color"]]
    if len(badges)!=1:
        return None
    i,=badges
    if i:
        adjective=terms[i-1]
        if source[adjective.end():terms[i].start()].isspace():
            for a in analyses[i-1]:
                if a.tag.POS!="ADJF" or "Apro" in a.tag or "Poss" in a.tag:
                    continue
                if a.normal_form in {"твой","ваш","свой","личный","настоящий","собственный","любимый","новый","старый","самый"}:
                    continue
                if any(n.tag.POS=="NOUN" and a.tag.case==n.tag.case and a.tag.number==n.tag.number
                       and (n.tag.number!="sing" or a.tag.gender==n.tag.gender) for n in analyses[i]):
                    return adjective.group()
    # In an explicit result clause the emphatic pronoun resumes the single
    # grammatical object of a completed action on a badge.
    following=source[terms[i].end():]
    result=re.fullmatch(r"\s*[:;]\s*(?:сам\s+он|он\s+сам)\s+([а-яё-]+)\s*[.!]?",following,re.I)
    if result and i and any(p.tag.POS=="VERB" and p.tag.tense=="past" and "tran" in p.tag
                            for readings in analyses[:i] for p in readings[:1]):
        if any(p.tag.POS=="ADJF" and p.tag.case=="nomn" and p.tag.gender=="masc" for p in _morph().parse(result[1])):
            return result[1]
    return None


def actual_hue(text,span,device,*,field_supported=False):
    if not span:
        return False
    property_query=json.dumps({"фраза":text,"прилагательное":span,"предмет":"значок / бейдж"},ensure_ascii=False)
    actor_query=json.dumps({"оригинал":text,"дословное_значение":span},ensure_ascii=False)
    hue,owner=device.option_scores([(QUALIFIER,property_query),(STATUS,actor_query)],list("ABCD"))
    attested=field_supported and any(p.tag.POS=="ADJF" and _COLORS.fullmatch(p.normal_form)
                                     for p in _morph().parse(span.casefold()))
    minimum=2 if attested else 4
    return (all(math.isfinite(x) for x in hue+owner) and _margin(hue,1)>=minimum and _margin(owner,1)>=2)


def _completed_inscription(text,span):
    prefix=masked_quotes(text)[:text.rfind(span)]
    if not _OWNED_SURFACE.search(prefix):
        return False
    matches=list(TOKEN.finditer(prefix))
    readings=[_morph().parse(m.group().casefold())[0] for m in matches]
    writes=[i for i,p in enumerate(readings) if p.normal_form in _WRITING_ACTION and
            (p.tag.tense=="past" or p.tag.POS=="PRTS")]
    if not writes:
        return False
    tail=prefix[matches[writes[-1]].end():]
    place=_OWNED_SURFACE.search(tail)
    if place is None:
        return False
    # The stated writing surface and quoted/literal content are the two direct
    # arguments of the completed production; a designer or engraver is not a surface.
    return bool(re.fullmatch(r"\s*(?:именно\s+)?",tail[:place.start()],re.I)
                and re.fullmatch(r"\s*(?:(?:надпись|слово|фразу|текст|буквы)\s*)?[:—–«„\"]?\s*",tail[place.end():],re.I))


@dataclass(frozen=True)
class Entity:
    literal: str
    lemma: str
    position: int


def _frame(text,domain,span):
    source=masked_quotes(text)
    offset=text.rfind(span)
    # The actual value's entire governing sentence supplies physical rivals.
    # Other sentences still reach the model as part of the original source.
    left=0
    right=len(source)
    for punctuation in re.finditer(r"[.!?;](?:\s+|$)",source):
        if punctuation.end()<=offset:
            left=punctuation.end()
        elif punctuation.start()>=offset+len(span):
            right=punctuation.start()
            break
    # If the current, literal-bearing clause itself identifies the item, the
    # nouns in a contrasting proposition or an author's introductory clause
    # are not alternate grammatical bearers of this literal.
    section=source[left:right]
    relative=offset-left
    edges=list(re.finditer(r":|,\s*(?:но|однако|зато|хоть|хотя|тогда как|а)\b\s*",section,re.I))
    stops=[(0,0),*((m.start(),m.end()) for m in edges),(len(section),len(section))]
    for (_,begin),(end,_) in zip(stops,stops[1:]):
        if not begin<=relative<end:
            continue
        local=section[begin:end]
        if any(_morph().parse(m.group().casefold())[0].normal_form in FIELD_OBJECTS[domain] for m in TOKEN.finditer(local)):
            left,right=left+begin,left+end
        break
    tokens=[]
    for match in TOKEN.finditer(source,left,right):
        word=match.group()
        parsed=_morph().parse(word.casefold())[0]
        tokens.append((match,parsed))
    all_lemmas={p.normal_form for _,p in tokens}
    named_shade=(domain=="color" and "название" in all_lemmas and bool(all_lemmas&{"цвет","оттенок","окраска"}))
    entities=[]
    for match,p in tokens:
        if p.tag.POS!="NOUN" or p.normal_form in CARRIERS[domain]|NON_ENTITIES:
            continue
        inside=offset<=match.start()<offset+len(span)
        if inside and (domain!="color" or named_shade):
            continue
        entities.append(Entity(match.group(),p.normal_form,match.start()))
    anchors=[e for e in entities if e.lemma in FIELD_OBJECTS[domain]]
    others=[e for e in entities if e.lemma not in FIELD_OBJECTS[domain]]
    status_check=bool(all_lemmas&(MENTAL|PROPOSING|TRANSFER))
    if domain=="name" and not has_addressee(source):
        status_check=True
    if not anchors:
        # Implicit objects are common after an explicit, accepted correction.
        # There is no noun comparison licensed by the source here.
        return None if not status_check else ([],True)
    if not others and not status_check:
        return None
    selected=sorted(entities,key=lambda e:abs(e.position-offset))[:6]
    if not any(e in selected for e in anchors):
        selected[-1]=min(anchors,key=lambda e:abs(e.position-offset))
    return sorted(selected,key=lambda e:e.position),status_check


def _decisive_unsupported(text,domain,span):
    # Use the candidate's clause; a newly confirmed result after a contrasting
    # old proposal is evaluated separately.
    clauses=[seg for seg in re.split(r"[.;!?]|,?\s+\b(?:но|однако|зато|а)\b",text,flags=re.I) if span in seg]
    if not clauses:
        return False
    for clause in clauses:
        source=masked_quotes(clause)
        words=list(TOKEN.finditer(source))
        ps=[_morph().parse(m.group().casefold())[0] for m in words]
        lemmas={p.normal_form for p in ps}
        if domain=="place":
            if lemmas&OTHER_PLACE and not lemmas&RESIDENCE:
                continue
            return False
        misplaced=False
        explicit=clause.rfind(span)
        for i,p in enumerate(ps[:-1]):
            if p.normal_form not in CARRIERS[domain]:
                continue
            head=i+1
            while head<len(ps) and ps[head].tag.POS=="ADJF":
                head+=1
            if head>=len(ps) or ps[head].tag.POS!="NOUN" or ps[head].tag.case!="gent":
                continue
            other=ps[head].normal_form
            if (other in FIELD_OBJECTS[domain]|CARRIERS[domain] or explicit<=words[head].start()<explicit+len(span)):
                continue
            # «цвет обивки вокруг значка» assigns colour to the upholstery.
            # A preposition connects the independently named target only as a
            # dependent of that other concrete noun.
            afterwards=ps[head+1:]
            if (afterwards and afterwards[0].tag.POS=="PREP"
                    and any(q.normal_form in FIELD_OBJECTS[domain] for q in afterwards)):
                misplaced=True
        if misplaced:
            continue
        foreign_possessor=False
        for i,p in enumerate(ps[1:],1):
            if p.normal_form not in FIELD_OBJECTS[domain]:
                continue
            adj=ps[i-1]
            stem=re.sub(r"(?:ский|ской)$","",adj.normal_form)
            related=(stem!=adj.normal_form and any(q.tag.POS=="NOUN" and "anim" in q.tag and q.is_known
                                                  for q in _morph().parse(stem)))
            if ("Poss" in adj.tag or adj.normal_form=="чужой" or related) and not has_addressee(source):
                foreign_possessor=True
        if foreign_possessor:
            continue
        if domain=="name" and lemmas&TRANSFER:
            other=any(p.tag.POS=="NOUN" and "anim" in p.tag and p.tag.case=="datv" for p in ps)
            if other and re.search(r"\b(?:ты|вы)\b",source,re.I):
                continue
        incomplete=any(p.tag.POS=="INFN" and p.normal_form in FUTURE_ACTION for p in ps)
        if lemmas&PROPOSING and incomplete:
            continue
        if lemmas&NARRATED and re.search(r"\b(?:как|будто|что)\b",source,re.I):
            continue
        return False
    return True


def _margin(values,target):
    return values[target]-max(v for i,v in enumerate(values) if i!=target)


def accepts_attribution(text,domain,span,device):
    if domain=="place":
        return not _decisive_unsupported(text,domain,span)
    if domain not in FIELD_OBJECTS:
        return True
    if _decisive_unsupported(text,domain,span):
        return False
    if domain=="color" and _anaphoric_paint(text,span):
        return True
    if domain=="fact" and _completed_inscription(text,span):
        return True
    if domain=="color" and modifier_of_badge(text)==span:
        frame=_frame(text,domain,span)
        if frame is None or not frame[1]:
            # Semantic generation/role/provenance already identified a hue.
            # Its source adjective agrees with this badge, irrespective of
            # another object appearing in a prepositional phrase.
            return True
    frame=_frame(text,domain,span)
    if frame is None:
        return True
    entities,status_check=frame
    choices=list("ABCDEFG"[:max(4,len(entities)+1)])
    options={"A":"Ни один из перечисленных; из текста ответ не следует."}
    for i,e in enumerate(entities):
        options[choices[i+1]]=e.literal
    question=json.dumps({"оригинал":text,"дословное_значение":span,"вопрос":QUESTION[domain],"варианты":options},
                        ensure_ascii=False)
    state={"оригинал":text,"дословное_значение":span}
    if domain=="name":
        state["уточнение"]="Определи хозяина именно названного животного. Кличка принадлежит животному, но кто его хозяин? Давший кличку может быть другим лицом."
    state=json.dumps(state,ensure_ascii=False)
    bearer,ownership=device.option_scores([(BEARER,question),(STATUS,state)],choices)
    if not all(math.isfinite(score) for row in (bearer,ownership) for score in row):
        return False
    if entities:
        applicable=bearer[:len(entities)+1]
        expected=[i+1 for i,e in enumerate(entities) if e.lemma in FIELD_OBJECTS[domain]]
        if not expected:
            return False
        match=max(applicable[i] for i in expected)
        rival=max(x for i,x in enumerate(applicable) if i not in expected)
        if match<=rival:
            return False
    owner=ownership[:4]
    if status_check:
        return _margin(owner,1)>=1
    # For competing physical objects a separate, confident negative reading of
    # the owner's relation still prevents a write.
    return max(owner[0],owner[2])<=owner[1]+2


def _anaphoric_paint(text,span):
    """An explicit completed re-use of the preceding quoted shade binds it to the second item."""
    tail=text[text.rfind(span)+len(span):]
    if re.search(r"\b(?:не|ни|нет|лишь|мечтал\w*|хотел\w*|планир\w*|предполаг\w*)\b",tail,re.I):
        return False
    if not re.search(r"^\s*[»”\"]\s*[,;]\s*(?:и|а|затем)\s+(?:именно\s+)?(?:в\s+этот\s+(?:же\s+)?цвет|"
                     r"этим\s+(?:же\s+)?цветом)\b",tail,re.I):
        return False
    pars=[_morph().parse(m.group().casefold())[0] for m in TOKEN.finditer(tail)]
    paint=any(p.normal_form in {"покрасить","окрасить","перекрасить","выкрасить"} and
              (p.tag.tense=="past" or p.tag.POS=="PRTS") for p in pars)
    return paint and owned_witness(tail,"color")


def contrast_predicate(text,domain,span):
    if domain!="color" or not has_addressee(masked_quotes(text)):
        return False
    for clause in re.split(r",\s*(?:хотя|хоть|тогда как|в то время как)\b",text,flags=re.I)[1:]:
        if span not in clause:
            continue
        rest=clause.replace(span," ",1)
        tokens=[_morph().parse(m.group().casefold())[0] for m in TOKEN.finditer(rest)]
        if (any(t.normal_form in FIELD_OBJECTS[domain] for t in tokens)
                and all(t.normal_form in FIELD_OBJECTS[domain]|{"и","сам","самый","этот","уже","теперь","сейчас","быть"}
                        for t in tokens)):
            return True
    return False
