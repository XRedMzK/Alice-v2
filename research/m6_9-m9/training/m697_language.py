"""Independent authored language anchors for M6.9.7."""

from training.m69_grounding import _words
from training.m695_language import LanguageCase


DEV = {
    ('en', 'ordinary'): (
        ('workshop', 'Before the pottery studio opens, the technician checks that the clay trap is clean. Buckets with different glazes go on separate shelves so that the lids can be put back on the right containers.'),
        ('workshop', 'The bicycle workshop has a drawer for screws and washers that still have a known size. Parts with worn threads go into a metal bin to be recycled at the end of the month.'),
        ('forecast', 'The first forecast arrived before sunrise with a warning for the headland. The afternoon bulletin was less cautious, but it still advised anyone going out in a small boat to bring a radio.'),
        ('notices', 'The noticeboard outside the hall is cleared on the first Monday of each month. Events in the following month can remain on the board if the organizer has put a date on the poster.'),
        ('cooking', 'A mixture of rye flour and water thickens as it rests. Add the water a little at a time, and cover the bowl until the dough can be handled without sticking to the spoon.'),
    ),
    ('en', 'narrative'): (
        ('porch', 'At dawn a paper parcel appeared on the porch. Inez picked it up and felt something inside shift against the string. No one across the street had seen who left it there.'),
        ('porch', 'Nora waited on the top step with one boot on. The other boot sat beside the gate where Sam had put it to dry, and rain began to gather in it.'),
        ('choir', 'The choir fell silent when the conductor closed his book. From the back of the room came a single uncertain note. The new singer turned red, then heard the others join in.'),
        ('fences', 'Beyond the fence lay a patch of bright grass the sheep had missed. Peter set down his basket and climbed over, only to find that his dog had already gone around the corner.'),
        ('ink', 'The last blue line on the map dissolved before Mae could copy it. She held the paper against the window and tried to remember which way the stream bent after the old bridge.'),
    ),
    ('ru', 'ordinary'): (
        ('workshop', 'В гончарной мастерской сухую глину держат отдельно от подготовленных смесей. Перед началом работы инструменты раскладывают на чистой доске, чтобы песок не попал на поверхность изделия.'),
        ('workshop', 'Детали разобранного механизма складывают в подписанные лотки. Мелкие шайбы подсчитывают сразу, потому что после промывки похожие размеры легко перепутать.'),
        ('forecast', 'По утрам станция передаёт сведения о ветре каждые два часа. Порывы у берега указывают отдельно, поскольку они мало похожи на ветер за лесной полосой.'),
        ('notices', 'Расписание субботней ярмарки вывешивают у двух входов. На обороте листа есть схема, по которой можно найти площадку для сдачи пустых ящиков.'),
        ('cooking', 'Луковицы для бульона лучше разрезать пополам, но не снимать последнюю сухую шелуху. Тогда готовый бульон приобретает тёплый золотистый оттенок.'),
    ),
    ('ru', 'narrative'): (
        ('porch', 'На крыльце стояла зелёная кружка, которой никто в доме не пользовался. Артём поднял её за ручку и увидел на дне тонкую записку, сложенную вчетверо.'),
        ('porch', 'На нижней ступеньке остались мокрые следы. Галя выглянула за дверь и услышала, как у забора застучало ведро, хотя на улице давно стих ветер.'),
        ('choir', 'Свет в зале включили только над сценой. Лида вышла первой, стараясь ступать тихо, и вдруг услышала собственное имя из самого дальнего ряда.'),
        ('fences', 'За низким плетнём виднелась та же дорожка, по которой они пришли. Алексей приготовился перелезть, но заметил под кустом калитку без защёлки.'),
        ('ink', 'Едва Миша провёл линию, как капля растеклась по бумаге. Он подвинул лист к батарее и стал рисовать второй берег на чистом краю.'),
    ),
    ('code', 'code'): (
        ('iteration', 'def every_second(items):\n    for index, item in enumerate(items):\n        if index % 2 == 0:\n            yield item\n'),
        ('iteration', 'def pad_to_multiple(length, multiple):\n    if multiple <= 0:\n        raise ValueError("expected a positive multiple")\n    return length + (-length % multiple)\n'),
        ('mapping', 'def compatible_options(defaults, overrides):\n    return {key: overrides.get(key, value)\n            for key, value in defaults.items()}\n'),
        ('strings', 'def count_leading_spaces(line):\n    stripped = line.lstrip(" ")\n    return len(line) - len(stripped)\n'),
        ('intervals', 'def interval_centres(bounds):\n    return [(left + right) / 2 for left, right in bounds if left < right]\n'),
    ),
}


TEST = {
    ('en', 'ordinary'): (
        ('repair', 'To report a fault at the swimming pool, give the attendant the lane number and the time you noticed it. The maintenance log has space for the name of the equipment and a short description.'),
        ('repair', 'When a handrail loosens, the caretaker first checks the screw holes and the wall behind them. Adding another screw is only useful if the material around the hole can still hold it.'),
        ('subscriptions', 'It takes two working days for changes to a newsletter subscription to reach the mailing service. The old address may receive one final issue if the distribution list was already prepared.'),
        ('library', 'Students returning a recording can drop it in the padded box beside the library counter. The staff scan the item later and send an acknowledgment to the borrower.'),
        ('bread', 'Rolls baked on a shallow tray cool faster than a single large loaf. Leave a little space between them on the rack or the steam escaping from one will soften the next.'),
    ),
    ('en', 'narrative'): (
        ('departure', 'A taxi slowed at the entrance and then passed without stopping. Tomas waved anyway before he noticed that the passenger inside was holding the same yellow scarf he had lost that morning.'),
        ('departure', 'Just as the bus doors closed, Sylvie remembered the cakes on the kitchen counter. She watched the driver put on his seat belt and realized she would have to tell the others.'),
        ('mystery', 'No one remembered moving the piano away from the wall. When the string trio returned the next morning, there was a little envelope lying in the space where the piano had stood.'),
        ('river', 'The dog reached the far bank first and shook water over the reeds. By then Rosa had found the narrow stones that made a dry path, but she was already laughing too hard to cross.'),
        ('mist', 'The row of houses slowly emerged from the mist. One blue door stood open, and a man in slippers was leaving breadcrumbs on the low wall for the birds.'),
    ),
    ('ru', 'ordinary'): (
        ('repair', 'О заявке на ремонт в бассейне дежурный сообщает технику после закрытия. В журнал нужно внести номер дорожки и примерное время, когда заметили неисправность.'),
        ('repair', 'Ослабленный поручень сначала снимают, чтобы проверить, не раскрошились ли стенки отверстий. Если крепление нужно заменить, новые точки отмечают только после осмотра стены.'),
        ('subscriptions', 'Данные о подписке на рассылку обновляются два рабочих дня. Если очередной список адресов уже собран, один выпуск может прийти на прежний почтовый ящик.'),
        ('library', 'Записи, взятые в читальном зале, возвращают через окно выдачи. Для хрупких носителей у стойки лежат конверты с мягкой подкладкой.'),
        ('bread', 'Булочки на плоском противне остывают быстрее целой буханки. Их оставляют на решётке с промежутками, чтобы снизу не скапливался пар.'),
    ),
    ('ru', 'narrative'): (
        ('departure', 'Перед поворотом такси сбавило ход, но проехало мимо. Саша успел разглядеть в окне детскую варежку и вспомнил, кому обещал позвонить после обеда.'),
        ('departure', 'Когда лодка отошла от причала, Надя поняла, что не взяла письмо. Она смотрела на остров, пока мотор набирал обороты, и мысленно повторяла его первую строчку.'),
        ('mystery', 'Утром под роялем нашлась катушка ниток. Никто из музыкантов не помнил, чтобы вчера в зале чинили занавес, а свежую строчку было видно даже с лестницы.'),
        ('river', 'Собака переплыла ручей первой и встала на камень. Лёша уже заметил мостик за изгибом, но сапоги были полны воды и возвращаться назад не имело смысла.'),
        ('mist', 'В тумане различался только свет над калиткой. Девочка осторожно пересекла улицу и остановилась у лавки, от которой пахло печёными яблоками.'),
    ),
    ('code', 'code'): (
        ('iteration', 'def first_available(items, eligible):\n    for item in items:\n        if eligible(item):\n            return item\n    return None\n'),
        ('iteration', 'def backward_pairs(items):\n    for index in range(len(items) - 2, -1, -1):\n        yield items[index], items[index + 1]\n'),
        ('mapping', 'def keep_nonempty(entries):\n    result = {}\n    for key, value in entries.items():\n        if value is not None:\n            result[key] = value\n    return result\n'),
        ('strings', 'def middle_word(text):\n    words = text.split()\n    if len(words) % 2 == 0:\n        return None\n    return words[len(words) // 2]\n'),
        ('intervals', 'def bounded_steps(total, step):\n    if step < 1:\n        raise ValueError("step must be positive")\n    return [min(index + step, total) for index in range(0, total, step)]\n'),
    ),
}


def build_language_cases(tokenizer, split):
    cases = []
    for (domain, category), rows in {'dev': DEV, 'test': TEST}[split].items():
        for index, (family, content) in enumerate(rows):
            case_id = f'697-language-{split}-{domain}-{category}-{index:02d}'
            source_id = f'697-authored-{split}-{domain}-{category}-{family}'
            tokens = tokenizer.encode_user_text(content)
            if not 0 < len(tokens) < 256 or any(token < 7 for token in tokens):
                raise ValueError(f'Independent CE document violates frozen token geometry: {case_id}')
            cases.append(LanguageCase(case_id=case_id, source=source_id, domain=domain, category=category, text=content))
    return tuple(cases)


def audit_independent_panels(tokenizer):
    from training import m695_language, m696_dialogue, m696_language, m697_dialogue

    splits = ('dev', 'test')
    language = {split: build_language_cases(tokenizer, split) for split in splits}
    dialogue = {split: m697_dialogue.build_dialogue_cases(split) for split in splits}
    old_language = [case for module in (m695_language, m696_language) for split in splits
                    for case in module.build_language_cases(tokenizer, split)]
    old_dialogue = [case for module in (m695_language, m696_dialogue) for split in splits
                    for case in module.build_dialogue_cases(split)]

    def overlap(current, historical, fields):
        checks = {}
        for name, selector in fields.items():
            dev, held = ({selector(case) for case in current[split]} for split in splits)
            checks[f'dev_test_{name}'] = len(dev & held)
            checks[f'prior_m695_m696_{name}'] = len((dev | held) & {selector(case) for case in historical})
        return checks

    collisions = {**overlap(language, old_language, {'ce_text': lambda c: _words(c.text),
                                                    'ce_id': lambda c: c.case_id, 'ce_family': lambda c: c.source}),
                  **overlap(dialogue, old_dialogue, {'dialogue_prompt': lambda c: _words(c.messages[-1]['content']),
                                                      'dialogue_id': lambda c: c.case_id})}
    if any(collisions.values()):
        raise ValueError('The independent language or dialogue panel overlaps a prior split')
    return {'overlap': collisions, 'documents': {split: len(rows) for split, rows in language.items()},
            'authored_source_families': {split: len({row.source for row in rows}) for split, rows in language.items()},
            'dialogues': {split: len(rows) for split, rows in dialogue.items()},
            'design': 'Fresh authored CE and dialogue panels. Source IDs group authored text variants within genre.'}
