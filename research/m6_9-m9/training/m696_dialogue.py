"""Hand-authored diagnostics for Russian and English ordinary dialogue."""

from dataclasses import dataclass

from training.m69_grounding import _words


@dataclass(frozen=True)
class DialogueCase:
    case_id: str
    language: str
    category: str
    messages: tuple[dict, ...]
    relevance_alternatives: tuple[str, ...]
    expected_fact: tuple[str, ...] = ()
    competing_fact: tuple[str, ...] = ()
    max_words: int | None = None
    prefix: tuple[str, ...] = ()
    min_words: int = 1


# Each row is independent. Fact prompts are prose, including the distractor.
# Exact lexical alternatives are used as diagnostics, without a collective score.
DEV = {
    'ru': {
        'ordinary': (
            ('Как подготовить велосипед к короткой поездке после зимы?', ('шины', 'тормоза', 'цепь', 'колёса')),
            ('Как убрать пыль с книжной полки, если книги нельзя мочить?', ('салфеткой', 'тряпкой', 'щёткой', 'сухой')),
        ),
        'fact': (
            ('Оля отнесла куртку в ремонт в понедельник. Забрать куртку можно в четверг, а брюки уже готовы. Когда забрать куртку?', ('четверг',), ('понедельник',)),
            ('За хлебом Рома идёт на Садовую, а ключи забирает на Речной. На какую улицу ему идти за ключами?', ('речную', 'речной', 'речная'), ('садовую', 'садовой')),
        ),
        'instruction': (
            ('Назови один инструмент для измерения температуры. Ответь одним словом.', ('термометр', 'градусник'), 1, ()),
            ('Начни ответ с «Совет». Как бережно высушить мокрую обувь?', ('сушить', 'обувь', 'бумагу', 'газеты', 'батареи'), 32, ('совет',)),
        ),
        'followup': (
            ('Я принесу к ужину салат и домашний хлеб.', 'Хорошо, это отлично подойдёт к супу.',
             'Что ты предложишь поставить на стол из того, что я приготовлю?', ('салат', 'хлеба', 'хлеб', 'салата')),
            ('Мне нужна тренировка дома без прыжков.', 'Хорошо, подберём спокойные движения.',
             'С какого упражнения лучше начать?', ('разминки', 'разминка', 'приседаний', 'растяжки', 'ходьбы')),
        ),
    },
    'en': {
        'ordinary': (
            ('How can I keep herbs fresh until tomorrow?', ('water', 'refrigerate', 'fridge', 'towel', 'container')),
            ('What should I pack for a short walk in light rain?', ('jacket', 'umbrella', 'waterproof', 'boots', 'raincoat')),
        ),
        'fact': (
            ('The blue folder is at reception. The yellow folder went upstairs with Mina. Which folder is at reception?', ('blue',), ('yellow',)),
            ('The repair shop closes at six today, while the pharmacy closes at eight. When does the repair shop close?', ('six', '6'), ('eight', '8')),
        ),
        'instruction': (
            ('Name one planet other than Earth. Use one word.', ('mars', 'venus', 'jupiter', 'saturn', 'mercury', 'uranus', 'neptune'), 1, ()),
            ('Start your answer with “Tip”. How can I cool soup quickly?', ('cool', 'ice', 'water', 'shallow', 'fridge', 'stir'), 32, ('tip',)),
        ),
        'followup': (
            ('I have rice and beans, and I need a quick dinner.', 'Those can make a simple, filling dinner.',
             'What would you cook with them?', ('rice', 'beans', 'bowl', 'burrito', 'soup', 'stew')),
            ('I am writing a thank-you note to a neighbour.', 'A short, specific message can feel personal.',
             'Can you give me a first sentence?', ('thank', 'thanks', 'appreciate', 'grateful')),
        ),
    },
}


TEST = {
    'ru': {
        'ordinary': (
            ('Как быстро проветрить комнату зимой, чтобы стены не успели остыть?', ('окно', 'проветрить', 'минут', 'сквозняк')),
            ('Что можно сделать с переспелыми бананами?', ('бананы', 'кекс', 'оладьи', 'смузи', 'заморозить', 'кашу')),
            ('Как попросить вежливо перенести встречу?', ('перенести', 'удобно', 'встречу', 'извините', 'пожалуйста')),
            ('Что проверить, если настольная лампа перестала загораться?', ('лампочку', 'провод', 'розетку', 'выключатель', 'питание')),
        ),
        'fact': (
            ('Вижу в переписке, что чай хранится в нижнем ящике, а кофе стоит на полке. Где искать чай?', ('нижнем ящике', 'нижний ящик'), ('на полке',)),
            ('Мы забронировали столик для Ани на пятницу, для Димы на субботу. На какой день бронь у Ани?', ('пятницу', 'пятница'), ('субботу', 'суббота')),
            ('Зелёный блокнот взял Лев, а красный оставила Вера. Какого цвета блокнот у Льва?', ('зелёный', 'зеленый', 'зелёного', 'зеленого'), ('красный', 'красного')),
            ('Поставщик обещал привезти стол в семь вечера, а стулья в девять. Во сколько привезут стол?', ('семь', '7', '19'), ('девять', '9', '21')),
        ),
        'instruction': (
            ('Напиши ровно два слова. Что часто кладут на голову зимой?', ('шапка', 'шапку', 'шапочка', 'шарф', 'ушанка'), 2, (), 2),
            ('Начни ответ с «Идея». Что положить в сумку перед поездкой на пляж?', ('полотенце', 'крем', 'воду', 'купальник', 'пляж'), 32, ('идея',)),
            ('Одним словом назови предмет, которым режут бумагу.', ('ножницы', 'ножом', 'нож', 'резак'), 1, ()),
            ('Начни ответ с «Да». Можно ли заморозить свежие ягоды?', ('заморозить', 'ягоды', 'морозилку', 'можно'), 25, ('да',)),
        ),
        'followup': (
            ('На даче отключили воду до вечера.', 'Тогда лучше заранее подумать о запасе.',
             'Что купить по пути домой?', ('воду', 'воды', 'бутылки', 'бутылку')),
            ('У меня есть полчаса до прихода гостей.', 'За это время можно сделать быстрые приготовления.',
             'Какой простой перекус подать?', ('бутерброды', 'фрукты', 'фруктов', 'сыр', 'овощи', 'тосты')),
            ('Я хочу заняться чтением перед сном.', 'Можно делать это понемногу, чтобы закрепить привычку.',
             'Сколько страниц начать читать за вечер?', ('страниц', 'страницы', 'страницу', 'немного')),
            ('Паспорт лежит в рюкзаке, а телефон заряжается на кухне.', 'Понял.',
             'Где лежит паспорт?', ('рюкзаке', 'рюкзак'), ('кухне', 'кухня')),
        ),
    },
    'en': {
        'ordinary': (
            ('How can I prevent my laptop from overheating on a blanket?', ('hard', 'surface', 'desk', 'vent', 'airflow', 'cooling')),
            ('What would help a plant survive while I am away for the weekend?', ('water', 'watering', 'soil', 'shade', 'wick')),
            ('How could I politely return something I borrowed late?', ('sorry', 'apologize', 'apology', 'thank', 'late', 'return')),
            ('What can I use a spare glass jar for?', ('store', 'storage', 'plant', 'vase', 'food', 'organize', 'jar')),
        ),
        'fact': (
            ('The meeting moved to Willow Room. The interviews stay in Cedar Room. Where is the meeting now?', ('willow',), ('cedar',)),
            ('Tariq ordered pears and Nia ordered apples. What fruit did Nia order?', ('apples', 'apple'), ('pears', 'pear')),
            ('I left the books on the bench and the gloves in the drawer. Where are the gloves?', ('drawer',), ('bench',)),
            ('The ferry leaves at nine, and the bus leaves at seven. When does the ferry leave?', ('nine', '9'), ('seven', '7')),
        ),
        'instruction': (
            ('Give one common kitchen utensil for stirring. Use one word.', ('spoon', 'whisk', 'spatula'), 1, ()),
            ('Begin with “Reminder”. What should I do before leaving a bike outside?', ('lock', 'secure', 'bike', 'bicycle'), 25, ('reminder',)),
            ('In at most five words, name a season with cold weather.', ('winter',), 5, ()),
            ('Begin with “Yes”. Can I reuse a shopping bag?', ('reuse', 'bag', 'bags', 'washing', 'clean'), 25, ('yes',)),
        ),
        'followup': (
            ('I am making a picnic and the forecast says it will be sunny.', 'That sounds like a good time for a picnic.',
             'What can I bring for sun protection?', ('sunscreen', 'hat', 'shade', 'umbrella', 'glasses')),
            ('I finally repaired my old radio.', 'That must feel satisfying.',
             'How could I celebrate in a small way?', ('music', 'listen', 'radio', 'celebrate', 'treat')),
            ('I only have fifteen minutes to tidy the living room.', 'You could concentrate on what visitors see first.',
             'What should I do first?', ('clutter', 'pick', 'clear', 'tidy', 'table', 'surface', 'put')),
            ('My water bottle is with Jade and my notebook is with Ellis.', 'Got it.',
             'Who has my notebook?', ('ellis',), ('jade',)),
        ),
    },
}


def build_dialogue_cases(split):
    pool = {'dev': DEV, 'test': TEST}[split]
    result = []
    for language, groups in pool.items():
        for category, rows in groups.items():
            for index, row in enumerate(rows):
                identifier = f'696-dialogue-{split}-{language}-{category}-{index:02d}'
                messages = ({'role': 'user', 'content': row[0]},)
                if category == 'fact':
                    case = DialogueCase(identifier, language, category, messages, row[1], row[1], row[2])
                elif category == 'instruction':
                    case = DialogueCase(identifier, language, category, messages, row[1], max_words=row[2], prefix=row[3],
                                        min_words=row[4] if len(row) == 5 else 1)
                elif category == 'followup':
                    messages += ({'role': 'assistant', 'content': row[1]}, {'role': 'user', 'content': row[2]})
                    fact = (row[3], row[4]) if len(row) == 5 else ((), ())
                    case = DialogueCase(identifier, language, category, messages, row[3], *fact)
                else:
                    case = DialogueCase(identifier, language, category, messages, row[1])
                result.append(case)
    return tuple(result)


def _contains(words, candidates):
    for candidate in candidates:
        pattern = _words(candidate)
        if pattern and any(words[i:i + len(pattern)] == pattern for i in range(len(words) - len(pattern) + 1)):
            return True
    return False


def score_dialogue(case, answer):
    words = _words(answer)
    echo = any(words and words == _words(turn['content']) for turn in case.messages)
    relevant = bool(words and not echo and _contains(words, case.relevance_alternatives))
    fact = None if not case.expected_fact else (
        relevant and _contains(words, case.expected_fact) and not _contains(words, case.competing_fact))
    followed = None
    if case.max_words is not None or case.prefix:
        within_limit = len(words) >= case.min_words and (case.max_words is None or len(words) <= case.max_words)
        prefix = not case.prefix or any(words[:len(_words(p))] == _words(p) for p in case.prefix)
        followed = bool(words and not echo and within_limit and prefix)
    return {'relevance_proxy': relevant, 'fact_recall': fact, 'instruction_following': followed,
            'prompt_echo': bool(echo), 'words': len(words)}
