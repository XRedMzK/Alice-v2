"""Counterbalance conditional clause order and personal choice against external advice."""

from training.m72_reader_ellipsis import _ADVICE, _CHOICE, _OCCASIONS


_ACTIONS = {
    "preference": (("если мне нужно сделать заказ для тебя", "если нас пригласят в гости"),
                   ("какой десерт ты предпочтёшь", "на какое лакомство падёт твой выбор")),
    "name": (("если мне нужно позвать твою кошку", "если твой котик заберётся на шкаф"),
             ("по какой кличке звать твою кошку", "каким именем мне обратиться к твоему коту")),
    "color": (("если я попытаюсь изобразить твой значок", "если мне захочется рассмотреть твой значок"),
              ("какой цвет я должен буду использовать", "какую расцветку я увижу")),
    "place": (("если я буду отправлять тебе открытку домой", "если мне нужно будет заполнить твой домашний адрес"),
              ("какой город придётся указать", "название какого города написать")),
    "fact": (("если я возьму для чтения твой жетон", "если мы заговорим о гравировке на твоём жетоне"),
             ("какое слово ты мне назовёшь", "какую надпись смогу прочесть")),
}


def conditional_pairs():
    rows = []
    for condition in _OCCASIONS:
        for questions, kind, op in ((_CHOICE, "preference", "current"), (_ADVICE, None, "ordinary")):
            for q in questions:
                main = q.rstrip("?").capitalize()
                rows.append((f"{main}, {condition[0].lower() + condition[1:]}?", kind, op))
    for kind, (conditions, questions) in _ACTIONS.items():
        for condition in conditions:
            for q in questions:
                rows.append((f"{q.capitalize()}, {condition}?", kind, "current"))
                rows.append((f"{condition.capitalize()}, {q}?", kind, "current"))
    return tuple(rows)
