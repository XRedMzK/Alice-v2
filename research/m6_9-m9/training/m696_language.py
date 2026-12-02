"""Fresh, authored RU/EN/code and narrative CE panels for M6.9.6."""

from training.m69_grounding import _words
from training.m695_language import LanguageCase


# Administrative family IDs group texts sharing a broad writing situation.
# The families are authored panel strata rather than claims of external provenance.
DEV = {
    ('en', 'ordinary'): (
        ('practice', 'The library has a separate desk for repairing damaged books. Put loose pages in a paper envelope and write the title on the outside. A staff member will attach the envelope to the return slip.'),
        ('practice', 'Before visitors can borrow a projector, a technician checks its cable and takes a photograph of the lens. The visitor signs for both items and returns them to the same office.'),
        ('weather', 'On a clear morning a thin cloud can still cast a sharp shadow over part of the valley. The shadow moves as the cloud drifts, even while the farms below remain dry.'),
        ('garden', 'The caretaker marks the seed trays with wooden labels. Each label names the plant and gives the date it was sown. Before watering, she checks the soil in several trays.'),
        ('market', 'The market opens early, but the bread stall is usually the last to unpack. Shoppers who want a loaf can buy vegetables first and come back when the baskets are ready.'),
    ),
    ('en', 'narrative'): (
        ('travel', 'Rowan reached the station before the lamps went out. He could see his sister across the tracks, trying to fold an enormous paper map. Neither of them knew the platform had changed.'),
        ('travel', 'A wooden boat waited at the last pier. Nessa balanced her parcel against one hip and stepped aboard, while the boatman counted the windows in the abandoned mill.'),
        ('memory', 'The sewing machine had belonged to Lila’s aunt. Every time the motor stopped, she heard a tiny click that reminded her of the kitchen clock in their old house.'),
        ('night', 'At midnight the lift stopped between floors. Felix reached for the emergency button, then noticed a faint tune coming from the apartment above him.'),
        ('mistake', 'Amir put down his tray and waved to the woman near the door. She waved back, although both of them soon realized they had mistaken each other for someone else.'),
    ),
    ('ru', 'ordinary'): (
        ('practice', 'В кладовой выделили полку для инструментов, которыми пользуются редко. После работы их протирают сухой тканью и возвращают на подписанное место. Так проще заметить, если пропала насадка.'),
        ('practice', 'Перед открытием выставки сотрудник проверяет служебные двери и отмечает время обхода. На столе у входа остаются карточки для посетителей и список дежурных.'),
        ('weather', 'После ночного похолодания вода в мелкой канаве покрылась тонкой коркой. На солнечном участке лёд растаял раньше, чем в тени деревянного забора.'),
        ('garden', 'Рассаду пересаживают утром в ящики с дренажными отверстиями. Землю предварительно увлажняют, чтобы молодые корни не пострадали при отделении от стенок стаканчика.'),
        ('market', 'Ремонтная мастерская принимает обувь с утра. Если требуется заменить подошву, мастер сначала осматривает швы и только потом называет срок и цену.'),
    ),
    ('ru', 'narrative'): (
        ('travel', 'Наконец появился нужный автобус. Саша спрятал билет в ладони и сел у окна. Во дворе соседнего дома кто-то уже собирал складные стулья после праздника.'),
        ('travel', 'Тропа вывела их к пустой сторожке. Вика постучала в дверь, хотя в окне не было света. За спиной шелестела трава, и издалека тянуло дымом.'),
        ('memory', 'Старая открытка застряла между страницами словаря. Лев узнал почерк бабушки и несколько минут разглядывал маленький пароход, нарисованный у нижнего края.'),
        ('night', 'На лестнице погасла лампа. Даша остановилась и достала из кармана ключи. Под её ногами скрипнула знакомая половица, и сразу стало спокойнее.'),
        ('mistake', 'Егор отнёс кормушку к калитке и принялся ждать. Лишь через минуту он заметил, что оставил пакет с зерном на кухонном столе.'),
    ),
    ('code', 'code'): (
        ('collections', 'def consecutive_runs(values):\n    runs = []\n    for value in values:\n        if runs and runs[-1][0] == value:\n            runs[-1][1] += 1\n        else:\n            runs.append([value, 1])\n    return tuple(tuple(run) for run in runs)\n'),
        ('collections', 'def merge_counts(left, right):\n    merged = left.copy()\n    for key, count in right.items():\n        merged[key] = merged.get(key, 0) + count\n    return merged\n'),
        ('geometry', 'def interval_overlap(left, right):\n    start = max(left[0], right[0])\n    stop = min(left[1], right[1])\n    return max(stop - start, 0)\n'),
        ('text', 'def wrap_paragraph(words, width):\n    line = []\n    for word in words:\n        if line and len(" ".join(line + [word])) > width:\n            yield " ".join(line)\n            line = []\n        line.append(word)\n    if line:\n        yield " ".join(line)\n'),
        ('pairs', 'def first_collision(pairs):\n    visited = set()\n    for x, y in pairs:\n        if (x, y) in visited:\n            return x, y\n        visited.add((x, y))\n    return None\n'),
    ),
}


TEST = {
    ('en', 'ordinary'): (
        ('building', 'The council replaced two benches outside the town hall. They put the new benches on a level paved area so the legs would not sink after a rainstorm. One old bench will be repaired for the park.'),
        ('building', 'A reception sign marks the temporary entrance at the east end of the building. Anyone who uses the main doors will find the lobby closed during the repairs. Staff can still exit through the side passage.'),
        ('kitchen', 'Yesterday’s bread can be sliced and dried in a low oven. Once it has cooled, it can be crushed into crumbs and kept in a sealed container for a few days.'),
        ('transit', 'During the morning closure the shuttle uses a different route. Its temporary stop is across the road from the usual shelter, beside the narrow path leading to the sports field.'),
        ('training', 'After a long walk, clean the mud from both shoes before putting them away. Loosen the laces so air can reach the inside. Direct heat can damage some types of material.'),
    ),
    ('en', 'narrative'): (
        ('arrival', 'Vera carried the box into the hall without looking down. Only when she reached the table did she notice the lid was open. A ribbon had caught on the brass handle and trailed behind her.'),
        ('arrival', 'The driver parked beneath the clock and turned off the engine. Hannah waited for a familiar whistle, but the courtyard remained quiet. In the passenger seat, a bag of apples rolled against the door.'),
        ('lost', 'Gareth checked every pocket for the folded receipt. It had slipped inside the lining of his coat, where he could feel it clearly but could not reach it.'),
        ('note', 'Milo reopened the note he had written at the lake. It said nothing about the swans. There was only a list of the names he had tried to remember during the walk.'),
        ('rain', 'By evening the rain had filled the old iron bucket. The neighbour tilted it carefully away from the steps. A small frog leaped from the rim and vanished into the thyme.'),
    ),
    ('ru', 'ordinary'): (
        ('building', 'Старую вывеску сняли перед покраской фасада. После высыхания краски монтажники проверят крепления и вернут буквы на прежнее место. Временный указатель стоит рядом с проходной.'),
        ('building', 'Во время ремонта жители пользуются лестницей со двора. У входа поставили поддон для грязной обуви и повесили расписание шумных работ. Вечером проход снова открывают.'),
        ('kitchen', 'Крупу пересыпают в чистую банку только после проверки упаковки. Если на дне лежит влажная слипшаяся масса, остаток лучше выбросить и протереть место хранения.'),
        ('transit', 'По воскресеньям касса на станции работает до обеда. После её закрытия билет можно купить в автомате у правого входа. Рядом висят схема линии и расписание.'),
        ('training', 'После долгого перерыва увеличивайте время занятия постепенно. Удобно записывать продолжительность каждой прогулки и отмечать, как вы чувствовали себя вечером.'),
    ),
    ('ru', 'narrative'): (
        ('arrival', 'Когда прозвенел звонок, Лена уже стояла у двери. Она поправила шарф и протянула хозяину небольшой свёрток. Внутри лежала фотография их первого школьного спектакля.'),
        ('arrival', 'Машина остановилась возле облупленной будки. Виктор вышел и несколько раз оглянулся на дорогу. Он ждал друзей, хотя с утра никому так и не сообщил точное место встречи.'),
        ('lost', 'Коля развязал тесёмку на папке и с удивлением увидел вместо чертежа карту города. Он сразу вспомнил, где оставил нужный лист, но библиотека уже закрылась.'),
        ('note', 'Нина прочитала черновик письма ещё раз. Ей не нравилось первое предложение. Она вычеркнула его и начала с того, что увидела по дороге к станции.'),
        ('rain', 'Утром на веранде пахло мокрым деревом. Дедушка переставил ботинки ближе к двери и пошёл разжигать печь. На крыльце остался след от кота.'),
    ),
    ('code', 'code'): (
        ('collections', 'def queue_from_notes(notes):\n    queued = []\n    known = set()\n    for note in notes:\n        key = note.casefold().strip()\n        if key and key not in known:\n            known.add(key)\n            queued.append(note)\n    return queued\n'),
        ('collections', 'def group_offsets(records):\n    offsets = {}\n    for offset, label in enumerate(records):\n        offsets.setdefault(label, []).append(offset)\n    return offsets\n'),
        ('geometry', 'def clamp_rectangle(rectangle, width, height):\n    left, top, right, bottom = rectangle\n    return (max(0, left), max(0, top), min(width, right), min(height, bottom))\n'),
        ('text', 'def common_suffix(left, right):\n    suffix = []\n    for a, b in zip(reversed(left), reversed(right)):\n        if a != b:\n            break\n        suffix.append(a)\n    return "".join(reversed(suffix))\n'),
        ('pairs', 'def widest_gap(points):\n    ordered = sorted(set(points))\n    if len(ordered) < 2:\n        return 0\n    return max(b - a for a, b in zip(ordered, ordered[1:]))\n'),
    ),
}


def build_language_cases(tokenizer, split):
    result = []
    for (domain, category), rows in {'dev': DEV, 'test': TEST}[split].items():
        for index, (family, text) in enumerate(rows):
            case_id = f'696-language-{split}-{domain}-{category}-{index:02d}'
            source_id = f'696-authored-{split}-{domain}-{category}-{family}'
            tokens = tokenizer.encode_user_text(text)
            if not 0 < len(tokens) < 256 or any(token < 7 for token in tokens):
                raise ValueError(f'Independent CE document violates frozen token geometry: {case_id}')
            result.append(LanguageCase(case_id=case_id, source=source_id, domain=domain, category=category, text=text))
    return tuple(result)


def audit_independent_panels(tokenizer):
    from training.m695_language import build_dialogue_cases as previous_dialogue
    from training.m695_language import build_language_cases as previous_language
    from training.m696_dialogue import build_dialogue_cases

    panels = {split: build_language_cases(tokenizer, split) for split in ('dev', 'test')}
    dialogues = {split: build_dialogue_cases(split) for split in panels}
    texts = {split: {_words(case.text) for case in records} for split, records in panels.items()}
    families = {split: {case.source for case in records} for split, records in panels.items()}
    prompts = {split: {_words(case.messages[-1]['content']) for case in records} for split, records in dialogues.items()}
    previous_texts = {_words(case.text) for split in panels for case in previous_language(tokenizer, split)}
    previous_prompts = {_words(case.messages[-1]['content']) for split in panels for case in previous_dialogue(split)}
    leakage = {
        'dev_test_text': len(texts['dev'] & texts['test']), 'dev_test_source': len(families['dev'] & families['test']),
        'dev_test_prompt': len(prompts['dev'] & prompts['test']),
        'prior_m695_text': len((texts['dev'] | texts['test']) & previous_texts),
        'prior_m695_prompt': len((prompts['dev'] | prompts['test']) & previous_prompts),
    }
    if any(leakage.values()) or any(len(texts[s]) != len(panels[s]) or len(prompts[s]) != len(dialogues[s]) for s in panels):
        raise ValueError('Authored CE or dialogue panel overlap')
    return {'overlap': leakage, 'documents': {s: len(p) for s, p in panels.items()},
            'authored_source_families': {s: len(p) for s, p in families.items()},
            'dialogues': {s: len(p) for s, p in dialogues.items()},
            'design': 'Hand-authored clean text and diagnostic dialogues. Source IDs identify predeclared clusters '
                      'of authored scenarios. The split is disjoint from M6.9.5 independent CE and dialogue.'}
