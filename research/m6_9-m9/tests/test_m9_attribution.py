"""Literal bearer selection and real status, independently of candidate generation."""
import importlib
import json
from pathlib import Path

import pytest

prefix="" if Path(__file__).with_name("m9_attribution.py").is_file() else "alice.runtime."
module=importlib.import_module(prefix+"m9_attribution")
semantic=importlib.import_module(prefix+"m9_semantic")


class Ballot:
    def __init__(self,selection,status=1):
        self.selection=selection
        self.status=status
        self.calls=0

    def option_scores(self,pairs,options):
        self.calls+=1
        question=json.loads(pairs[0][1])
        assert pairs[0][0]==module.BEARER and pairs[1][0]==module.STATUS
        assert "память" not in question and "личный значок" not in question["вопрос"].lower()
        match=next(k for k,v in question["варианты"].items() if v==self.selection)
        def one(i):
            return [10. if j==i else 0. for j in range(len(options))]
        return one(options.index(match)),one(self.status)


@pytest.mark.parametrize("d,s,text,answer,allowed",[
    ("color","янтарный","На твоём значке янтарный шнурок.","шнурок",False),
    ("color","янтарный","На твоём шарфе янтарный значок.","значок",True),
    ("fact","Мост","На чехле с твоим жетоном стоит «Мост».","чехле",False),
    ("fact","Мост","На твоём жетоне в чехле написано «Мост».","жетоне",True),
    ("name","Перец","У твоего кота сосед — кролик по кличке Перец.","кролик",False),
    ("name","Перец","Рядом с кроликом твой кот по кличке Перец.","кот",True),
])
def test_source_item_competition_uses_indicated_concrete_word(d,s,text,answer,allowed):
    device=Ballot(answer)
    assert module.accepts_attribution(text,d,s,device)==allowed
    if d=="color" and module.modifier_of_badge(text)==s:
        assert allowed and device.calls==0
    else:
        assert device.calls==1


@pytest.mark.parametrize("d,s,text",[
    ("fact","Риф","По проектному предписанию твой жетон должен нести слово Риф."),
    ("fact","Риф","Ты воображаешь, как на твоём жетоне появляется слово Риф."),
    ("name","Риф","Твоему коту предложили дать кличку Риф."),
    ("name","Риф","Ты отдала соседке кота с именем Риф."),
    ("name","Риф","Маминого кота зовут Риф."),
])
def test_nonactual_or_foreign_claim_does_not_become_an_event(d,s,text):
    assert not module.accepts_attribution(text,d,s,None)


@pytest.mark.parametrize("d,s,text",[
    ("fact","Предложить","Текст на твоём жетоне теперь «Предложить»."),
    ("name","Риф","Тебе подарили кота с именем Риф."),
    ("color","алый","Твой шарф серый, но значок алый."),
])
def test_literal_word_completed_transfer_or_distinct_state_is_not_a_structural_denial(d,s,text):
    assert not module._decisive_unsupported(text,d,s)


def test_a_proposal_or_a_different_owner_keeps_separate_model_verification():
    source="Кот теперь носит кличку Тир, я заполнил бланк."
    assert not module.accepts_attribution(source,"name","Тир",Ballot("Кот",status=2))
    assert module.accepts_attribution(source,"name","Тир",Ballot("Кот",status=1))


def test_locative_ambiguity_resolved_only_by_a_current_registered_city():
    assert semantic._canonical("Кирове","place")=="Киров"
    assert semantic._canonical("Мурманске","place")=="Мурманск"
    assert semantic._canonical("Кирове","name")=="Кирове"
    assert semantic._canonical("Кирове","fact",quoted=True)=="Кирове"


def test_a_confirmed_main_clause_retains_a_reported_background():
    assert semantic.eligible("Как ты уже упоминала, сейчас ты живёшь в Твери.")
    assert not semantic.eligible("Как ты уже упоминала, наверное, сейчас ты живёшь в Твери.")


def test_a_concessive_attributive_predicate_targets_only_its_actual_head():
    assert module.contrast_predicate("Твой платок серый, хотя значок и алый.","color","алый")
    assert not module.contrast_predicate("Твой платок серый, хотя значок соседа и алый.","color","алый")


@pytest.mark.parametrize("place,text,residence",[
    ("Омске","Ты действительно работаешь в Омске.",False),
    ("Калуге","Как ты говорила, теперь ты учишься в Калуге.",False),
    ("Твери","Ты теперь и живёшь, и работаешь в Твери.",True),
    ("Сочи","Сочи — твой постоянный дом; летом ты работаешь в городе Сочи.",True),
])
def test_place_of_activity_vs_an_explicitly_confirmed_residence(place,text,residence):
    assert module.accepts_attribution(text,"place",place,None)==residence


@pytest.mark.parametrize("text,deny",[
    ("Оттенок подкладки под твоим значком — пепельный.",True),
    ("Оттенок твоего значка на подкладке — пепельный.",False),
    ("У твоего значка цвет морской волны.",False),
])
def test_genitive_bearer_and_locative_reference_have_different_roles(text,deny):
    value="морской волны" if "волны" in text else "пепельный"
    assert module._decisive_unsupported(text,"color",value)==deny


@pytest.mark.parametrize("text,span,owner",[
    ("На банке указано «Оникс», а именно в этот цвет покрасили твой бейдж.","Оникс",True),
    ("На банке указано «Оникс», а именно в этот цвет покрасили его бейдж.","Оникс",False),
    ("На банке указано «Оникс», а именно в этот цвет не покрасили твой бейдж.","Оникс",False),
])
def test_completed_colour_assignment_by_unique_demonstrative_reference(text,span,owner):
    assert module._anaphoric_paint(text,span)==owner


def test_a_complete_contrast_does_not_include_irrelevant_items_as_possible_bearers():
    assert module._frame("Кофта сероватая, хотя твой бейдж и медный.","color","медный") is None
    assert module._frame("Мастер закрыл футляр: на твоём жетоне надпись Перо.","fact","Перо") is None


@pytest.mark.parametrize("text,word",[
    ("У тебя на воротнике малиновая эмаль и серый значок.","серый"),
    ("На синем чехле у тебя шафрановый бейдж.","шафрановый"),
    ("На значке у тебя серая ленточка.",None),
    ("Я снял с твоей куртки бейдж: сам он лиловый.","лиловый"),
    ("Твой шарф лежал под значком: сам он лиловый.",None),
])
def test_raw_agreeing_badge_modifier_or_emphatic_object_predicate(text,word):
    assert module.modifier_of_badge(text)==word


@pytest.mark.parametrize("text,literal,assigned",[
    ("Мастер уже выбил на твоём жетоне фразу Росинка.","Росинка",True),
    ("По чертежу мастер нанёс на сам твой медальон слово Ритм.","Ритм",True),
    ("Мастер выбил на коробке с твоим жетоном слово Ритм.","Ритм",False),
    ("Гравёр работал над твоим жетоном, но на упаковку нанёс слово Ритм.","Ритм",False),
])
def test_completed_writing_proves_actual_surface_independently_of_agent_and_design(text,literal,assigned):
    assert module._completed_inscription(text,literal)==assigned


@pytest.mark.parametrize("relative,permitted",[
    ("тебе подарила соседка",True),("вам уже отдали родители",True),("ты подарила соседке",False),
    ("тебе передали на время",False),("тебе хотели подарить родители",False),
])
def test_completed_dative_recipient_is_distinguished_from_donee_or_a_planned_transfer(relative,permitted):
    assert semantic._transferred_to_owner(relative)==permitted


def test_qualifier_source_proposal_requires_independent_semantic_type_and_current_holder():
    class Qualifier:
        def __init__(self,hue,owner):
            self.hue,self.owner=hue,owner
        def option_scores(self,pairs,options):
            assert pairs[0][0]==module.QUALIFIER and pairs[1][0]==module.STATUS
            vals=lambda i:[10 if j==i else 0 for j in range(4)]
            return vals(self.hue),vals(self.owner)
    text="У тебя на пальто шёлковый бейдж."
    for qualified,owner,accepted in [(1,1,True),(0,1,False),(1,2,False),(3,3,False)]:
        assert module.actual_hue(text,"шёлковый",Qualifier(qualified,owner))==accepted


@pytest.mark.parametrize("text,span,owner",[
    ("У кошки, которую тебе подарила заводчица, кличка Вьюга.","Вьюга",True),
    ("У кота, которого родители тебе отдали, имя Рельс.","Рельс",True),
    ("У кошки, которую ты подарила заводчице, кличка Вьюга.","Вьюга",False),
    ("У кошки, которую тебе собираются подарить родители, кличка Вьюга.","Вьюга",False),
    ("У кошки, которую тебе подарила заводчица, есть сестра по имени Вьюга.","Вьюга",False),
])
def test_restrict_naming_argument_to_matrix_after_proving_owner_relative(text,span,owner):
    binding=semantic.Binding(span,span)
    assert semantic._source_certified(text,semantic.Candidate("name",binding))==owner


@pytest.mark.parametrize("routed,span,accepted",[(True,"лиловый",True),(False,"лиловый",False),
                                                  (True,"мягкий",False),(True,"деревянный",False)])
def test_registered_hue_requires_colour_field_and_positive_independent_reading(routed,span,accepted):
    class Moderate:
        def option_scores(self,*args):
            return [0,3,0,0],[0,5,0,0]
    assert module.actual_hue("На пальто у тебя "+span+" бейдж.",span,Moderate(),field_supported=routed)==accepted
