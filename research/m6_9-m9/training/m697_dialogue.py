"""Independent ordinary dialogue and prose binding diagnostics for M6.9.7."""

from training.m696_dialogue import DialogueCase


DEV = {
    'ru': {
        'ordinary': (
            ('Как быстро высушить промокшую бумажную карту?', ('разложить', 'полотенце', 'воздух', 'сушить')),
            ('Что положить рядом с дверью, чтобы не забыть пакет для сдачи вещей?', ('ключи', 'записку', 'напоминание', 'ручку двери')),
        ),
        'fact': (
            ('Для Алёны оставили фиолетовый зонт, для Олега зелёный. Какой зонт взять Алёне?', ('фиолетовый',), ('зелёный', 'зеленый')),
            ('Коробку забирают в четверг, а папку нужно отнести во вторник. Когда заберут коробку?', ('четверг',), ('вторник',)),
        ),
        'instruction': (
            ('Одним словом назови инструмент, которым забивают гвозди.', ('молоток', 'молотком'), 1, ()),
            ('Начни со слова «Первое». Как уменьшить эхо в пустой комнате?', ('ковёр', 'ковер', 'шторы', 'ткань'), 35, ('первое',)),
        ),
        'followup': (
            ('Я хочу сделать быстрый гарнир из гречки.', 'Давай возьмём небольшую кастрюлю.',
             'Что ещё понадобится кроме крупы?', ('вода', 'воды', 'соль', 'соли')),
            ('Мы нашли резиновые сапоги у калитки, а куртку в сарае.', 'Хорошо, они на участке.',
             'Где именно лежит куртка?', ('в сарае', 'сарай'), ('калитки', 'калитка')),
        ),
    },
    'en': {
        'ordinary': (
            ('How can I stop a rug from sliding on a wooden floor?', ('pad', 'grip', 'tape', 'underlay')),
            ('What should I check before borrowing a library audiobook?', ('format', 'device', 'download', 'loan', 'compatibility')),
        ),
        'fact': (
            ('Casey left the compass at the shelter and the lantern inside the cabin. Where is the lantern?', ('cabin',), ('shelter',)),
            ('My sister takes the twelve o’clock train. I take the one at three. When do I leave?', ('three', '3'), ('twelve', '12')),
        ),
        'instruction': (
            ('In one word, name a tool used to tighten a bolt.', ('wrench', 'spanner', 'socket'), 1, ()),
            ('Start with “Beforehand”. How can I make sure the guests find the side entrance?', ('sign', 'directions', 'map', 'message'), 35, ('beforehand',)),
        ),
        'followup': (
            ('I would like to hang a poster without marking a wall.', 'Some removable fasteners might help.',
             'What should I look for at the store?', ('strips', 'adhesive', 'putty', 'removable')),
            ('Ruth keeps the tickets in her tote and the snack in her coat.', 'We should remember that when we leave.',
             'Where are the tickets?', ('tote', 'bag'), ('coat',)),
        ),
    },
}


TEST = {
    'ru': {
        'ordinary': (
            ('Чем убрать мелкие крошки между клавишами выключенной клавиатуры?', ('щёткой', 'щеткой', 'воздухом', 'кисточкой')),
            ('Что сделать, чтобы нарезанное яблоко меньше темнело в дорогу?', ('лимон', 'лимоном', 'сок', 'соком', 'кислота')),
            ('Как вежливо спросить соседа, не видел ли он мою посылку у двери?', ('здравствуйте', 'подскажите', 'извините', 'посылку')),
            ('Как защитить ножки деревянного стула, который часто двигают по плитке?', ('накладки', 'войлок', 'подкладки', 'фетр')),
        ),
        'fact': (
            ('Раиса сдала лыжи на склад у парка, а коньки оставила на балконе. Где теперь лыжи?', ('на складе', 'склад', 'у парка'), ('балконе', 'балкон')),
            ('Коля записан на репетицию на восемь утра. Для Толи начало на десять. Во сколько начнёт Толя?', ('десять', '10'), ('восемь', '8')),
            ('Серебряная пуговица лежит в коробке, медная в жестяной банке. Какого цвета пуговица в коробке?', ('серебряная', 'серебряного', 'серебряный'), ('медная', 'медного', 'медный')),
            ('До Липовой улицы едет трамвай, до Вишнёвой автобус. Как добраться до Вишнёвой?', ('автобус', 'автобусом'), ('трамвай', 'трамваем')),
        ),
        'instruction': (
            ('Назови одним словом то, чем отмечают место в книге.', ('закладка', 'закладкой', 'закладку'), 1, ()),
            ('Начни со слова «Да». Можно ли использовать старую наволочку вместо мешка для белья?', ('наволочку', 'наволочка', 'бельё', 'белье'), 30, ('да',)),
            ('Не больше трёх слов. Какой месяц наступает после мая?', ('июнь',), 3, ()),
            ('Сначала напиши «Шаг». Что проверить, если в походном фонаре погас свет?', ('батарейки', 'батарея', 'заряд', 'контакты'), 35, ('шаг',)),
        ),
        'followup': (
            ('Я хочу посадить зелень на подоконнике.', 'На светлом окне для неё найдётся место.',
             'Какую зелень проще вырастить из семян?', ('укроп', 'петрушку', 'базилик', 'салат', 'кресс')),
            ('На участке после дождя остались лужи.', 'Возможно, земля плохо пропускает воду.',
             'Что можно проверить до покупки нового грунта?', ('уклон', 'дренаж', 'почву', 'плотность')),
            ('Молоко в дверце холодильника, а сыр на нижней полке.', 'Поняла, всё разложено.',
             'Где сыр?', ('нижней полке', 'нижняя полка'), ('дверце', 'дверца')),
            ('На пробежку я взяла ключ от дома, а ключ от гаража отдала Вите.', 'Хорошо, их не нужно искать в одной связке.',
             'У кого ключ от гаража?', ('витя', 'вити', 'вите'), ('от дома',)),
        ),
    },
    'en': {
        'ordinary': (
            ('How can I remove candle wax from a metal tray without scratching it?', ('freeze', 'chill', 'plastic', 'warm', 'soften')),
            ('Where should I keep spare batteries so they do not roll around?', ('box', 'container', 'package', 'case', 'drawer')),
            ('How can I ask a colleague for feedback without interrupting a busy morning?', ('schedule', 'later', 'message', 'convenient', 'when')),
            ('What can I do with leftover cooked rice besides reheating it on its own?', ('fried rice', 'stir fry', 'soup', 'pudding', 'salad')),
        ),
        'fact': (
            ('Jo keeps the receipts in a blue box and the labels in a red box. Which box holds the receipts?', ('blue',), ('red',)),
            ('The camera goes to Leah after lunch. Milo will take the microphone. Who gets the microphone?', ('milo',), ('leah',)),
            ('The community hall opens at seven, the clinic at eight. When can we enter the hall?', ('seven', '7'), ('eight', '8')),
            ('I put the wool scarf on the hook, and the gloves are by the gate. Where is the scarf?', ('hook',), ('gate',)),
        ),
        'instruction': (
            ('In one word, name something that shows which way is north.', ('compass',), 1, ()),
            ('Start with “Tip”. How can I keep an envelope from getting wet on a walk?', ('bag', 'plastic', 'pocket', 'waterproof'), 30, ('tip',)),
            ('In at most three words, name the month that comes before March.', ('february',), 3, ()),
            ('Begin with “Yes”. Can I use a cotton cloth instead of paper towels to wipe a table?', ('cloth', 'cotton', 'wash', 'towel'), 30, ('yes',)),
        ),
        'followup': (
            ('I will make a small sign for the front garden.', 'It should be easy to read from the path.',
             'What should I change if the letters are too faint?', ('contrast', 'dark', 'paint', 'bold', 'thicker')),
            ('I bought peaches that are still firm.', 'They may soften if you leave them out.',
             'How can I tell when they are ready to eat?', ('soft', 'give', 'smell', 'fragrant')),
            ('The new sheets are in the chest and the pillowcases are in the wardrobe.', 'Good, I can put them out before dinner.',
             'Where should I look for the pillowcases?', ('wardrobe',), ('chest',)),
            ('My aunt will meet Theo at the museum and Eli at the cafe.', 'I can help keep track of that.',
             'Where will she meet Theo?', ('museum',), ('cafe', 'café')),
        ),
    },
}


def build_dialogue_cases(split):
    bank = {'dev': DEV, 'test': TEST}[split]
    cases = []
    for language, kinds in bank.items():
        for category, rows in kinds.items():
            for index, row in enumerate(rows):
                case_id = f'697-dialogue-{split}-{language}-{category}-{index:02d}'
                messages = ({'role': 'user', 'content': row[0]},)
                if category == 'followup':
                    messages += ({'role': 'assistant', 'content': row[1]}, {'role': 'user', 'content': row[2]})
                    expected, competing = (row[3], row[4]) if len(row) == 5 else ((), ())
                    case = DialogueCase(case_id, language, category, messages, row[3], expected, competing)
                elif category == 'fact':
                    case = DialogueCase(case_id, language, category, messages, row[1], row[1], row[2])
                elif category == 'instruction':
                    case = DialogueCase(case_id, language, category, messages, row[1], max_words=row[2], prefix=row[3])
                else:
                    case = DialogueCase(case_id, language, category, messages, row[1])
                cases.append(case)
    return tuple(cases)
