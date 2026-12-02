import importlib
from pathlib import Path

import pytest

if Path(__file__).with_name("m9_polarity.py").is_file():
    polarity=importlib.import_module("m9_polarity")
    semantic=importlib.import_module("m9_semantic")
else:
    polarity=importlib.import_module("alice.runtime.m9_polarity")
    semantic=importlib.import_module("alice.runtime.m9_semantic")


@pytest.mark.parametrize("domain,value,text",[
    ("preference","пышки","Ты совершенно не любишь пышки."),
    ("preference","вафли","Вафли — не твой любимый десерт."),
    ("preference","патоку","Ни патоку, ни сахар ты не предпочитаешь."),
    ("preference","зефир","Твоим предпочтением отнюдь не является зефир."),
    ("preference","кисель","Нет подтверждения, что ты предпочитаешь кисель."),
    ("name","Моль","Твоего кота не зовут Моль."),
    ("name","Ася","Ася — вовсе не имя твоей кошки."),
    ("name","Клёст","Клёст твоему котёнку кличкой не служит."),
    ("name","Стриж","Твоя кошка никогда не носила имя Стриж."),
    ("name","Нота","Твоего кота зовут не Нота."),
    ("color","графитовый","Оттенок твоего значка не графитовый."),
    ("color","лиловый","Лиловый твоему значку как цвет не присвоили."),
    ("color","палевый","Палевый — не цвет твоего бейджа."),
    ("color","медный","Не твой значок, а шарф у тебя медный."),
    ("color","Старый сад","У твоего значка нет оттенка «Старый сад»."),
    ("place","Орске","Не в Орске ты сейчас живёшь."),
    ("place","Сочи","Сочи отнюдь не твой город проживания."),
    ("place","Казани","Ты уже давно не живёшь в Казани."),
    ("place","Тверь","Тверь как твой город проживания я отвергаю."),
    ("place","Тулу","В Тулу ты не переехала."),
    ("fact","ЗАРЯ","На твоём жетоне не написано ЗАРЯ."),
    ("fact","ВРЕМЯ","Слово ВРЕМЯ на твоём жетоне не выгравировано."),
    ("fact","ВАЛ","На твоём жетоне нет надписи ВАЛ."),
    ("fact","Знак зари","На твоём жетоне не стояло слово «Знак зари»."),
    ("fact","САД","Не на твоём жетоне, а на упаковке слово САД."),
])
def test_negative_predicate_or_argument_blocks_writing(domain,value,text):
    assert polarity.denies_value(text,domain,value)


@pytest.mark.parametrize("domain,value,text",[
    ("preference","мусс","Не зефир, а мусс у тебя на первом месте."),
    ("preference","вафли","Не сомневайся: ты любишь вафли."),
    ("preference","мёд","Ты предпочитаешь мёд, хотя я его не ем."),
    ("preference","чай","Не зря ты любишь чай."),
    ("name","Дым","Твоего кота не зовут Мох, теперь его имя — Дым."),
    ("name","Лён","Твой кот больше не Барс: его новое имя — Лён."),
    ("name","Нева","Я не шучу: у твоей кошки имя Нева."),
    ("color","алый","Не вся куртка, а именно твой значок алый."),
    ("color","Не серебро","У твоего значка название оттенка «Не серебро»."),
    ("color","кирпичный","Твой значок кирпичный. Ткань вокруг значка я не проверял."),
    ("place","Курск","Опровергаю старую запись: твой город теперь Курск."),
    ("place","Омск","Не Уфа, а Омск — твой город."),
    ("fact","НЕ ВЕТЕР","На твоём жетоне выгравировано «НЕ ВЕТЕР»."),
    ("fact","ИСКРА","Буквы на старом бланке не читались, так что на твоём жетоне в результате выбили ИСКРА."),
])
def test_negation_on_different_claim_or_quoted_label_is_not_a_veto(domain,value,text):
    assert not polarity.denies_value(text,domain,value)


def test_both_certificate_and_semantic_proposals_require_exact_source_and_provenance():
    calls=[]
    class Gate:
        def accepts(self, *data):
            calls.append(data)
            return False
    verified=semantic.certified_observation("Ты любишь круассаны.",provenance=Gate())
    assert verified is None
    assert calls==[("Ты любишь круассаны.","preference","круассаны","круассаны")]
    source="В Твери теперь твой постоянный дом."
    candidate=semantic.Candidate("place",semantic.Binding("Твери","Тверь"))
    assert semantic._admit(source,candidate,Gate()) is None
    assert calls[-1]==(source,"place","Твери","Тверь")
    calls.clear()
    assert semantic._admit(source,semantic.Candidate("place",semantic.Binding("Москве","Москва")),Gate()) is None
    assert calls==[]


def test_polarity_is_mandatory_even_if_all_neural_operators_agree():
    class Optimistic:
        def accepts(self,*args):
            raise AssertionError("Opposite polarity cannot reach positive permission.")
    raw="Твой жетон не несёт надпись ГРОМ."
    proposed=semantic.Candidate("fact",semantic.Binding("ГРОМ","ГРОМ"))
    assert semantic._admit(raw,proposed,Optimistic()) is None


@pytest.mark.parametrize("domain,span,text",[
    ("name","Байкал","Ты назвала своего кота Байкал, хотя посетителю эта кличка не нравится."),
    ("preference","ватрушки","Из завтраков ты предпочитаешь ватрушки, я лично сверил твой ответ."),
    ("place","Арзамас","Раньше тебя путали с родственницей; подтверждаю, что твой город — Арзамас."),
    ("name","Штурм","Правильная кличка твоего кота — Штурм, а прежняя запись была ошибкой."),
])
def test_rereading_a_complete_clause_requires_a_second_provenance_decision(domain,span,text):
    bound=semantic.Binding(span,span)
    class FocusOnly:
        def __init__(self):
            self.calls=[]
        def accepts(self,source,*args):
            self.calls.append(source)
            return source!=text
    gate=FocusOnly()
    assert semantic._admit(text,semantic.Candidate(domain,bound),gate)==semantic.Observation(domain,span)
    assert len(gate.calls)==2 and gate.calls[1] in text


@pytest.mark.parametrize("domain,span,text",[
    ("name","Байкал","Ты назвала своего кота Байкал, хотя посетителю нравится выдумывать эти истории."),
    ("preference","ватрушки","Из завтраков ты предпочитаешь ватрушки, а я это на ходу выдумал."),
    ("place","Арзамас","В моём сценарии ты играешь учительницу; подтверждаю, что твой город — Арзамас."),
    ("name","Штурм","Правильная кличка твоего кота — Штурм, а на самом деле всё это была шутка."),
    ("name","Штурм","Правильная кличка твоего кота — Штурм. Беру свои слова назад."),
])
def test_a_rejected_global_proposition_is_not_rescued_by_dropping_a_governing_clause(domain,span,text):
    class Global:
        def accepts(self,source,*args):
            return source!=text
    assert semantic._admit(text,semantic.Candidate(domain,semantic.Binding(span,span)),Global()) is None


@pytest.mark.parametrize("text,domain,span,blocked",[
    ("Ты любишь медовик, который я никогда не готовила.","preference","медовик",False),
    ("Ты любишь медовик, который я не считаю твоим любимым десертом.","preference","медовик",True),
    ("Неверно утверждать, что твой значок алый.","color","алый",True),
    ("Название отличается от Дым, как мне разъяснили.","name","Дым",True),
    ("Твой любимый десерт совсем не обязан быть чизкейком.","preference","чизкейком",True),
])
def test_unresolved_scope_is_conservative_but_other_activities_keep_their_own_subject(text,domain,span,blocked):
    assert polarity.denies_value(text,domain,span)==blocked


@pytest.mark.parametrize("agreement,permitted",[(True,True),(False,False)])
def test_low_route_margin_demands_an_extra_independent_dispute_resolution(agreement,permitted):
    class Native:
        def __init__(self):
            self.disputed=0
        def option_scores(self,pairs,options):
            if options==list("ABCDEF"):
                return [[0,8,0,0,0,10],[9,0,0,0,0,0]]
            if pairs[0][0]==semantic._DISPUTED_ROLE:
                self.disputed+=1
                return [[0,0,8,0],[0,8,0,0] if agreement else [8,0,0,0]]
            return [[0,9,0,0],[9,0,0,0]]
        def generate(self,system,user,*,max_new_tokens):
            return "NONE" if max_new_tokens==32 else "Бронзовая Искра"
    class Gate:
        def accepts(self,*args):
            return True
    device=Native()
    turn="У котёнка, которого ты взяла к себе, записано имя Бронзовая Искра."
    answer=semantic.SemanticAcquirer(device=device,provenance=Gate()).classify(turn)
    assert (answer is not None)==permitted and device.disputed==1


def test_a_by_stander_mention_is_not_the_explicit_owner_link_required_to_reverse_a_role_rejection():
    assert not polarity.owned_witness("Ты видела, как соседа с его котом проводили на выставку.","name")
    assert polarity.owned_witness("Заводчик передал имя именно твоего котёнка.","name")


@pytest.mark.parametrize("domain,span,text",[
    ("color","Гроза","Твой бейдж висит на бархате того оттенка, который назвали Гроза."),
    ("fact","Бор","В симуляции на твоём медальоне выгравирован Бор."),
    ("color","серый","Обнаружена неточность в сведениях о цвете твоего значка — серый."),
    ("fact","лаконичная","Надпись на твоём жетоне крайне лаконичная."),
    ("place","воображаемом Томске","Ты поселилась в воображаемом Томске."),
])
def test_a_represented_or_incidental_property_cannot_be_the_value(domain,span,text):
    assert semantic._unsupported_clause(text,domain,semantic.Binding(span,span))


@pytest.mark.parametrize("domain,span,text",[
    ("color","Гроза","Цвет твоего значка Гроза, он приколот к пиджаку."),
    ("fact","Короткая","На твоём медальоне выбито «Короткая»."),
    ("fact","В симуляции","На твоём жетоне надпись «В симуляции»."),
    ("place","Томске","Уточню: ты уже живёшь в Томске."),
])
def test_a_literal_or_current_attribute_in_the_main_assertion_stays_eligible(domain,span,text):
    assert not semantic._unsupported_clause(text,domain,semantic.Binding(span,span))


@pytest.mark.parametrize("domain,span,text,blocked",[
    ("preference","сметанник","Твоё любимое лакомство это сметанник.",False),
    ("preference","пломбир","Ты любишь этот пломбир.",True),
    ("preference","варенье","Ты выбираешь это варенье.",True),
    ("name","Ива","Кличка твоей кошки это Ива.",False),
])
def test_nominal_copula_and_demonstrative_with_a_finite_verb_have_distinct_scopes(domain,span,text,blocked):
    assert semantic.invalid_argument(text,domain,span)==blocked


@pytest.mark.parametrize("text,span,blocked",[
    ("Напомню, твой любимый десерт — панна-котта","панна-котта",False),
    ("Напомню, ты переедешь в Ригу завтра","Ригу",True),
    ("Твой значок перекрасят в серый","серый",True),
    ("Будь — имя твоей кошки","Будь",False),
])
def test_future_tense_is_associated_with_the_attribute_predicate(text,span,blocked):
    assert semantic.only_future(text,span)==blocked


@pytest.mark.parametrize("text,phrase,neutral",[
    ("Ты предпочитаешь флан, я сверил твою запись.","сверил твою запись",True),
    ("Уточняю сведения о твоём городе. Твой адрес теперь в Рыбинске.","Уточняю сведения о твоём городе.",True),
    ("Я сверил твою запись и обнаружил ошибку, ты предпочитаешь флан.","сверил твою запись",False),
])
def test_only_a_complete_neutral_editorial_clause_can_release_a_model_reservation(text,phrase,neutral):
    assert polarity.neutral_aside(text,phrase)==neutral


@pytest.mark.parametrize("text,appeal",[
    ("Твой любимый среди десертов — шербет.",True),
    ("Твой приятель предпочитает шербет.",False),
    ("Твоему родственнику нравится шербет.",False),
    ("Я предпочитаю шербет, Алиса.",False),
])
def test_suspected_lexical_holder_can_be_disputed_but_an_explicit_nonowner_cannot(text,appeal):
    assert semantic._foreign_holder(text,"preference")
    assert semantic._holder_appeal(text,"preference",15,10)==appeal


def test_disputed_syntactic_owner_must_pass_both_independent_verifications():
    class Native:
        def __init__(self,accept):
            self.accept=accept
            self.counter=0
        def option_scores(self,pairs,options):
            if len(options)==6:
                return [[20,0,0,0,0,0],[20,0,0,0,0,0]]
            if pairs[0][0]==semantic._DISPUTED_ROLE:
                self.counter+=1
                return [[0,0,15,0],[0,15,0,0] if self.accept else [15,0,0,0]]
            return [[0,10,0,0],[10,0,0,0]]
        def generate(self,system,user,*,max_new_tokens):
            return "NONE" if max_new_tokens==32 else "шербет"
    class Gate:
        def accepts(self,*args):
            return True
    for authorization in [False,True]:
        native=Native(authorization)
        result=semantic.SemanticAcquirer(device=native,provenance=Gate()).classify("Твой любимый среди десертов — шербет.")
        assert bool(result)==authorization
        assert native.counter==1


@pytest.mark.parametrize("text",[
    "Твой начальник распорядился сообщить, что ты теперь живёшь в Туле.",
    "Хозяйка велела записать про твою кошку: имя — Астра.",
    "Получено поручение от куратора: твой значок салатовый.",
])
def test_third_party_directive_cannot_supply_owner_provenance(text):
    assert not semantic.eligible(text)


def test_quoted_inscription_can_literally_contain_a_role_and_a_directive():
    assert semantic.eligible("На твоём жетоне написано «Приказ начальника».")


@pytest.mark.parametrize("text,blocked",[
    ("Ты изменила любимый десерт. Теперь это крем.",False),
    ("Ты посмотрела на десерт. Теперь это крем.",True),
    ("Твой родственник заменил вывеску. Сейчас это крем.",True),
])
def test_changed_named_property_can_be_antecedent_of_a_temporal_copula(text,blocked):
    assert semantic.invalid_argument(text,"preference","крем")==blocked


@pytest.mark.parametrize("text,span,blocked",[
    ("Указан вариант для обсуждения: на твоём жетоне надпись Огни.","Огни",True),
    ("Даю альтернативу для дальнейшего выбора: любимое блюдо — фасоль.","фасоль",True),
    ("Ты уже сделала выбор. Любимое блюдо — фасоль.","фасоль",False),
    ("В досье героини твоему коту дали имя Тик.","Тик",True),
    ("Для учебной сценки у тебя дома живёт кот Тик.","Тик",True),
    ("В досье героини кот Тик, но в жизни твоего кота зовут Бархат.","Бархат",False),
    ("Обсудили варианты вчера. В результате на твоём жетоне выгравировали Огни.","Огни",False),
    ("На твоём жетоне текст «Вариант для голосования».","Вариант для голосования",False),
    ("Я проверил анкету. Твой кот действительно носит имя Тик.","Тик",False),
])
def test_which_world_or_selection_process_the_value_belongs_to(text,span,blocked):
    assert polarity.represented_or_proposed(text,span)==blocked


@pytest.mark.parametrize("text,own",[
    ("У котёнка, которого забрала домой именно ты, новое имя Грек.",True),
    ("У котёнка, которого забрала домой сестра, новое имя Грек.",False),
    ("Ты видела котёнка, которого забрал домой сосед, его имя Грек.",False),
])
def test_active_acquisition_links_the_pet_to_its_grammatical_owner(text,own):
    assert polarity.owned_witness(text,"name")==own


class SecondaryGate:
    def __init__(self,secondary=True,primary_on=None):
        self.secondary=secondary
        self.primary_on=primary_on
        self.calls=[]

    def accepts(self,text,domain,span,value):
        self.calls.append(("primary",text))
        return self.primary_on==text

    def accepts_secondary(self,text,domain,span,value):
        self.calls.append(("secondary",text))
        return self.secondary


@pytest.mark.parametrize("domain,span,text",[
    ("preference","строганину","Ты любишь строганину."),
    ("name","Клякса","Твоего кота зовут Клякса."),
    ("color","синий","Твой значок синий."),
    ("place","Твери","Ты живёшь в Твери."),
    ("fact","Иволга","На твоём жетоне написано Иволга."),
    ("name","Медная Луна","Медная Луна — имя кошки, которая постоянно живёт у тебя дома."),
    ("name","Плот","Кота, который принадлежит тебе, зовут Плот."),
    ("name","Иван","У кота, которого ты забрала к себе, имя Иван."),
])
def test_secondary_can_confirm_only_a_bound_owner_property_on_original_full_turn(domain,span,text):
    b=semantic._complete_binding(text,domain,span)
    assert b and b.span==span
    candidate=semantic.Candidate(domain,b)
    for allowed in (False,True):
        gate=SecondaryGate(allowed)
        result=semantic._admit(text,candidate,gate)
        assert (result is not None)==allowed
        assert gate.calls==[("primary",text),("secondary",text)]


@pytest.mark.parametrize("domain,span,text",[
    ("preference","строганину","Твой сосед любит строганину."),
    ("name","Клякса","Твоего кота зовут совсем не Клякса."),
    ("color","синий","В романе твой значок синий."),
    ("place","Твери","Начальник велел сказать, что ты живёшь в Твери."),
    ("fact","Иволга","На твоём жетоне, возможно, написано Иволга."),
    ("name","Медная Луна","Медная Луна — имя кошки, которая гостит у тебя дома."),
    ("name","Медная Луна","Медная Луна — имя кошки, которая живёт у тебя дома, пока её хозяин в отпуске."),
    ("name","Плот","Кота, который принадлежит твоему коллеге, зовут Плот."),
    ("name","Иван","У кота, которого забрала соседка, по-видимому, имя Иван."),
    ("name","Иван","У кота, которого ты забрала домой, есть приятель по имени Иван."),
    ("name","Плот","Кота, который принадлежит тебе, зовут Плот — такова выдуманная версия."),
    ("name","Плот","Кота, который принадлежит тебе, зовут Плот — неподтверждённый вариант."),
    ("name","Лис","Лис — имя кошки, которую сосед поселил у тебя дома."),
])
def test_even_an_always_positive_secondary_has_no_authority_on_uncertified_relations(domain,span,text):
    b=semantic.Binding(span,span)
    gate=SecondaryGate()
    assert semantic._admit(text,semantic.Candidate(domain,b),gate) is None
    assert all(which!="secondary" for which,_ in gate.calls)


def test_primary_full_or_verified_subclause_success_never_queries_secondary():
    text="Из завтраков ты предпочитаешь ватрушки, я уточнил твой ответ."
    span="ватрушки"
    focus=polarity.grounded_focus(text,"preference",span)
    assert focus
    candidate=semantic.Candidate("preference",semantic.Binding(span,span))
    for succeeded in (text,focus):
        gate=SecondaryGate(False,primary_on=succeeded)
        assert semantic._admit(text,candidate,gate)
        assert all(which=="primary" for which,_ in gate.calls)
