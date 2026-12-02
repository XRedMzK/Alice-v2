"""Independent authored CE passages and diverse free-generation prefixes."""

from training.m695_language import LanguageCase


_CONTINUATION = {
    'dev': {
        ('ru', 'narrative'): (
            'К вечеру над низиной рассеялся дым. Мальчик вернулся к перевёрнутой тачке и посмотрел на дорогу.',
            'Едва стрелка дошла до полудня, секретарь снял трубку. На другом конце линии долго молчали.',
            'Катя убрала с подоконника пустую рамку. Под ней обнаружилась тщательно очерченная дата.',
            'Старый лифт остановился между этажами. Антон положил пакет на пол и прислушался к шагам.',
            'У края настила горел один фонарь. Его круг света не доставал до лодки, но хорошо освещал рябь.',
            'Гости вошли одновременно и в одинаковых пальто. Маша сначала перепутала, кому протянуть письмо.',
            'Лёгкий снег никак не скрывал следы от велосипеда. На повороте цепочка следов внезапно обрывалась.',
            'Пётр пробовал не заглядывать под крышку. Оттуда всё равно доносилось тихое шуршание.',
        ),
        ('ru', 'explanation'): (
            'Картонный макет устойчивее, если опорные полосы складывать вдоль ребра. Это легко проверить на неровной поверхности.',
            'Белая ткань высыхает на воздухе быстрее, когда её раскладывают отдельно. Между слоями остаётся меньше влаги.',
            'В большой очереди полезно указывать порядок обслуживания. Тогда сотруднику реже приходится выяснять, кто пришёл первым.',
            'Скорость ручья зависит от глубины и наклона русла. На плоских участках вода обычно растекается шире.',
            'Листья одних растений поворачиваются к солнцу в течение дня. У других заметнее разница между утром и вечером.',
            'Небольшой блокнот проще разметить по датам, чем по темам. Поиск становится удобнее, если на каждой странице есть заголовок.',
            'Деревянные детали меняют размеры при изменении влажности. Особенно сильно это заметно поперёк длинных волокон.',
            'Угол склона на карте можно приблизительно оценить по горизонталям. Чем ближе идут линии, тем круче подъём.',
        ),
        ('ru', 'conversation'): (
            '— Я записала обе даты, но не понимаю, какую из них вынести в заголовок. — Давай сначала посмотрим, что именно объявляем.',
            'Коллеги, до завтра можно исправить схему рассадки. Напишите, если кому-нибудь понадобится место рядом с дверью.',
            '— Принести большую салфетку или хватит маленькой? — Сначала измерь стол, у него необычная ширина.',
            'Привет! Спасибо за фотографии. На первой видно канцелярию, а на второй почти невозможно разобрать номер.',
            '— Ты обещал объяснить, откуда берутся отметки в журнале. — Сегодня покажу пример, но начнём с пустой строки.',
            'Добрый день. Хочу перенести встречу на более поздний час, потому что утренний поезд прибудет только к одиннадцати.',
            '— В каком ящике запасные конверты? — Их перенесли в высокий шкаф, пока на столе сушат чертежи.',
            'Я оставила на стойке две коробки. Если придёт курьер, передай маленькую, а большую пока не открывай.',
        ),
        ('ru', 'list'): (
            'Список вещей на короткую прогулку по набережной. Сначала проверяем прогноз, затем кладём в сумку',
            'Доступные часы для репетиции. В пятницу остаётся ранний вечер, в субботу',
            'Проверка перед отправкой письма. Адрес получателя указан, тема заполнена, после этого',
            'Порядок осмотра выставки. На первом этаже находятся фотографии, в конце коридора',
            'Идеи для школьного стенда. Понадобятся чистая бумага, мягкие карандаши',
            'Инвентарь для упаковки чашек. На верхней полке оставлены рулон бумаги, шнур',
            'Заметки к беседе. Повторить дату начала, уточнить размер группы и обсудить',
            'Подготовка обуви к поездке. Сначала очистить подошвы, затем проверить',
        ),
        ('en', 'narrative'): (
            'The coins slipped from the folded map when Edith opened it. One rolled beneath the gate and out of sight.',
            'Hugh had expected to find a sleeping dog near the stove. Instead the chair itself was warm.',
            'A pair of wool gloves hung from the empty ticket window. When the clock rang, somebody moved behind the glass.',
            'Mina tied the ribbon twice, once for each stop the parcel had to make. She packed it beside the old calendar.',
            'The balcony had been painted while they were away. The flowers, however, were still leaning toward their former corner.',
            'Theo kept the small bell upright until the last customer left. Then he turned it over and shook out a folded note.',
            'On the third landing Iris noticed the same photograph she had seen in the hallway, with one person missing.',
            'For a moment the frozen pond looked like a sheet of paper. As she crossed it, the clouds wrote shadows along the edge.',
        ),
        ('en', 'explanation'): (
            'A loose paper label is easier to read when it has a flat backing. A stiff card can keep its corners in place.',
            'Some trees drop their leaves in response to short days. Others respond strongly to temperature or to a dry season.',
            'The edge of a table is a convenient reference for checking whether two shelves are parallel. Measure at both ends before adjusting them.',
            'Old printer paper sometimes curls toward the side that holds more moisture. Resting the packet in a dry room can reduce the difference.',
            'The corners of a rug turn upward when its backing is under tension. A little weight along the edge can help it lie flat.',
            'A river marker shows the height of water at one place. Nearby stretches may rise at different times after a storm.',
            'Warm air often rises inside a tall stairwell. Opening a door at one end changes how much cooler air can enter at another.',
            'Dividing a route into short segments makes estimates easier to update. Record the turns before adding the distance of each segment.',
        ),
        ('en', 'conversation'): (
            '“Do we tell the front desk about the missing folder?” he asked. “Yes, but find out which label was on it first.”',
            'Thanks for sending both versions of the drawing. The wider one fits the cabinet, although the numbers along its edge are too small.',
            '“Did you reserve the courtyard for Thursday?” “I asked about Thursday, but the booking message says Tuesday.”',
            'Hello, I found the blue umbrella next to the coat stand. Let me know if it belongs to you or one of your visitors.',
            '“May I move the last chair?” “Give me a minute to check whether anyone is still coming back after the break.”',
            'Can we meet at the eastern entrance instead? The path around the fountain is closed while the surface is drying.',
            '“The invoice arrived without our name on it.” “Forward it to me with the date and the address printed at the bottom.”',
            'I can collect the box before six. If the shop closes early, please leave it with the person at the adjoining counter.',
        ),
        ('en', 'list'): (
            'The first items for the packing table are tissue paper, a shallow tray, and',
            'Notes for opening the community room: switch on the lamps, unfold the chairs, and',
            'A simple pocket guide for the orchard begins with the opening hours, the names of the trees, and',
            'Three checks before setting out: the address is written down, the key is in a pocket, and',
            'Topics for the evening sketch class are curves, shading, and',
            'In the lower drawer you will find loose envelopes, spare rubber bands, and',
            'Write down the date, place a ruler beside the object, then',
            'The request form asks for a telephone number, the best time to call, and',
        ),
    },
    'holdout': {
        ('ru', 'narrative'): (
            'Утром на стекле остался отпечаток ладони. Бабушка протёрла соседнее окно, но к этому не притронулась.',
            'Автобус ушёл без неё, однако у старой остановки появился знакомый велосипед. На раме была привязана красная лента.',
            'Миша вытащил из шкафа высокий кувшин. Внутри перекатывалась пуговица, которую он искал всё лето.',
            'Лёгкий ветер занёс в зал несколько белых лепестков. Музыканты решили, что окно открыто этажом выше.',
            'Из-под калитки выполз тонкий шнур. Максим потянул за него и услышал звон ключей.',
            'Лиза оставила один конёк на лавке и поехала за братом. Вернувшись, она увидела на лавке пару чужих рукавиц.',
            'Хозяйка поставила зеркало напротив узкой двери. Теперь в полдень из дальней комнаты был виден весь коридор.',
            'Дежурный перелистнул журнал и увидел своё имя на вчерашней странице. Подпись показалась ему знакомой.',
        ),
        ('ru', 'explanation'): (
            'Широкие бумажные полосы коробятся при одностороннем увлажнении. Лучше сначала проверить небольшую пробу от того же листа.',
            'Мокрый щебень темнеет, потому что капли меняют отражение света от поверхности. При просушке прежний цвет постепенно возвращается.',
            'В общей папке даты помогают собирать документы по порядку. Название файла стоит начинать с года, затем указывать месяц и число.',
            'Дорожные указатели легче заметить на фоне однотонной стены. Сложный рисунок за надписью отнимает часть контраста.',
            'В маленькой духовке поддоны, поставленные близко друг к другу, ограничивают циркуляцию воздуха. Сверху и снизу изделия могут пропечься по-разному.',
            'Книга с закладкой закрывается ровнее, если лента лежит вдоль корешка. Толстую закладку лучше оставлять между свободными страницами.',
            'В чехле для стула требуется запас на швы. Его измеряют после подгонки деталей по форме сиденья.',
            'Светильники с одинаковой яркостью могут давать свет разного оттенка. Это заметнее, если сравнивать их на белой стене.',
        ),
        ('ru', 'conversation'): (
            'Доброе утро! На стойке уже оставили бумаги для заказа. Я заберу их после того, как подпишут нижний лист.',
            '— Слышала, мост открыли снова? — Пока только пешеходную дорожку, к машинам это объявление не относится.',
            'Наверное, я указал не тот подъезд. Если видишь дверь с зелёным козырьком, нужно пройти за угол.',
            '— Можно забрать книгу без обложки? — Да, но вложи внутрь записку, чтобы её правильно отметили.',
            'Здравствуйте. Прикладываю эскиз полки и два варианта ручек. Подойдёт любой вариант, который есть у вас на складе.',
            '— Придёшь до начала экскурсии? — Я успею к первому выступлению, но у входа, скорее всего, будет очередь.',
            'Я вернула чашки на поднос. Одну с трещиной оставила в отдельной коробке около раковины.',
            '— Какой конверт нести Лене? — Подписан длинный, а короткий нужен для квитанций.',
        ),
        ('ru', 'list'): (
            'Итоги осмотра сада. У дальней грядки сломалась табличка, вдоль дорожки нужно убрать',
            'Что взять в читальный зал. Паспорт, лист для выписок, карандаш',
            'Пункты памятки для волонтёра. Поздороваться с гостями, показать гардероб',
            'Перечень небольших улучшений у входа. Подкрасить перила, заменить половик',
            'Места для хранения рисунков. Большие листы идут в папку, открытки',
            'Варианты для тихого вечера. Можно пересадить цветы, перебрать фотографии',
            'Список покупок к поездке. Нужны одноразовые стаканчики, небольшая сумка',
            'План проверки старого велосипеда. Прокрутить оба колеса, проверить звонок',
        ),
        ('en', 'narrative'): (
            'The station master left the shutters half open. Pigeons gathered on the strip of sunlight that fell across the counter.',
            'Nora reached into the vase for the lost ring and drew out a button instead. It belonged to a jacket she had never owned.',
            'The tailor put a fresh ribbon across the torn package. Behind him the customer glanced at the writing on the wall.',
            'When the orchard gate shut, Mara heard a second latch close further inside. None of the people nearby seemed to notice.',
            'The phone rang after the caretaker unplugged it. He returned to the desk and saw the little green lamp flash again.',
            'The promise had been written on the back of a train ticket. Edith turned it over, but the ink had spread in the rain.',
            'Jude packed the accordion into a box that was too shallow. As he reached for another box, something chimed upstairs.',
            'At the end of the sandbar the pair of boots pointed in opposite directions. The smaller footprints stopped beside them.',
        ),
        ('en', 'explanation'): (
            'A straw mat becomes more even after it has rested flat for several hours. Rolling it in the opposite direction can leave a fresh curve.',
            'The chalk line on a football pitch can wash away quickly in heavy rain. Its position is easier to restore when the corners are still marked.',
            'A little space beneath a cupboard allows the door to swing without rubbing. Check this clearance after changing the flooring.',
            'Someone reading a printed list can scan short items more quickly when their first words are distinct. Keep the descriptions in the same order.',
            'A metal spoon feels cooler than a wooden one at room temperature. The difference comes from how fast each material transfers heat.',
            'A muddy path usually dries first at the edges. Cars and walkers can leave different patterns that show where water remains.',
            'A wide stripe is easier to see on a moving object. Several narrow stripes may appear to merge when the object passes quickly.',
            'A stack of trays can tip when its heaviest piece is near the top. Place wide pieces near the bottom before adding smaller ones.',
        ),
        ('en', 'conversation'): (
            '“Would you like to sign the register now?” “Give me a moment. The entry at the bottom has the wrong date.”',
            'I found the receipt in a small envelope under the book. The address is readable, but the corner with the total has torn off.',
            '“Please ask whether the shop is open in the afternoon.” “I will call, and I will write down the time they give me.”',
            'Good evening. I can bring one spare set of gloves. Tell me which size you need before I leave the house.',
            '“Can we lend both rulers to the group upstairs?” “Lend them the long one. The people at this table still need the short ruler.”',
            'I would like to change the end of the route. The shaded path will be easier for the children after lunch.',
            '“That box was supposed to go downstairs.” “Then let us label it before someone puts it back on the shelf.”',
            'Thanks for checking the delivery address. I have corrected the street name and added instructions for the gate.',
        ),
        ('en', 'list'): (
            'Local tickets include the morning tour, the afternoon sketch class, and',
            'A short list for opening the workshop: clear the table, check the light, and',
            'For a small outdoor tasting, carry large cups, a notebook, several spoons, and',
            'The repairs on this shelf are straightforward: tighten the left screw, remove the torn label, and',
            'Weekday signs to replace this month are the entrance notice, the library hours, and',
            'Add to the itinerary the quiet path along the hedge, the courtyard bell, and',
            'For the front desk record when each guest entered, which key they took, and',
            'Choose two pictures for the first page, arrange the captions below both, and',
        ),
    },
}


_LANGUAGE = {
    'dev': {
        ('ru', 'ordinary'): (
            'На городском складе таблички хранят отдельно от стоек. Дежурный подписывает пакеты и ставит на нижней полке всё, что заберут только в конце недели.',
            'В лагере утром проверяют уровень воды в больших ёмкостях. Запас пополняют до обеда, а ручные кружки держат отдельно, чтобы не ставить их на крышки.',
            'В маленьком кабинете удобнее печатать этикетки сразу после записи номера заказа. Подписи лучше оставлять достаточно крупными, чтобы их видели из коридора.',
            'Весной в саду колышки вынимают из рыхлой почвы и сушат в тени. После этого можно отмыть землю мягкой щёткой, не снимая старую разметку.',
            'Библиотека принимает старые газеты, если на них сохранилась дата. У выпусков без номера сотрудник отдельно проверяет название и год по каталогу.',
        ),
        ('ru', 'narrative'): (
            'Вера подошла к высокому оконцу и увидела красный автобус, которого не было в расписании. Водитель не открыл дверь, но постучал пальцем по стеклу.',
            'Павел взял из кармана билет и понял, что в темноте держит точно такой же, как вчера. У кассы его уже ждала девочка с конвертом.',
            'За мокрым ветром было трудно разобрать мелодию. Однако Соня узнала её по короткой паузе и пододвинула складной стул к стене.',
            'Коля выставил перед собой все белые миски, хотя для гостей хватило бы двух. На дне одной он наконец заметил маленькую царапину в форме буквы.',
            'В доме давно заменили лестницу, но ключ внизу по-прежнему крутили двумя руками. Гость не знал об этом и решил подождать хозяйку во дворе.',
        ),
        ('en', 'ordinary'): (
            'The forms for the garden contest will be on the shelf above the light switch. Bring them to the office on any weekday before noon, with one photograph of the plot.',
            'Hand towels can be folded in thirds before they go on the storage rack. Leave soft cloths on the lower shelf and put the stiff brushes in the shallow tray.',
            'The station publishes a list of parcels that have been waiting more than two weeks. A clerk removes the entries after the owner signs the collection book.',
            'The workshop reuses clear jars for nails and clamps. Sharp metal pieces should be put in a tray with a lip, so that someone lifting it can set it down safely.',
            'A small notice near the school gate shows which rooms are open after the final bell. Families should meet their children by the matching label.',
        ),
        ('en', 'narrative'): (
            'Dora waited until everyone else had gone through the doorway. The wooden handle slipped out in her hand, and she carried it down two floors before noticing.',
            'On the seat of the bicycle there was a tiny gray pebble. Ian picked it up and found a square of fresh paint beneath it.',
            'The train entered a stretch of sunlight as Bea unfolded the map. A bridge she thought she knew was drawn in a different place.',
            'When the younger singer reached the steps, the hall was quieter than she had expected. Three empty chairs stood in a straight line beside the curtain.',
            'Frank let the bell ring twice, then held its rim against his sleeve. The old lady at the gate recognized the pattern and opened her umbrella.',
        ),
        ('code', 'code'): (
            'def rolling_three(values):\n    for offset in range(len(values) - 2):\n        yield values[offset:offset + 3]\n',
            'def reverse_index(entries):\n    positions = {}\n    for name, value in entries.items():\n        positions.setdefault(value, []).append(name)\n    return positions\n',
            'def zip_with_missing(left, right):\n    from itertools import zip_longest\n    return list(zip_longest(left, right, fillvalue=None))\n',
            'def longest_blank_run(flags):\n    run = best = 0\n    for flag in flags:\n        run = 0 if flag else run + 1\n        best = max(best, run)\n    return best\n',
            'def append_suffix_once(label, suffix):\n    if label.endswith(suffix):\n        return label\n    return label + suffix\n',
        ),
    },
    'holdout': {
        ('ru', 'ordinary'): (
            'Заявки на школьную выставку собирают в читальном зале. После проверки работ дежурный возвращает ученикам листки с номером будущего места на стенде.',
            'В помещении для костюмов свободные вешалки отмечают оранжевой лентой. Имена исполнителей пишут на бирках, а не на ткани, чтобы надписи не испортили одежду.',
            'Перед подачей заявки на ремонт мебели стоит снять размеры в трёх точках. Старые панели бывают слегка выгнуты, поэтому одна мерка может оказаться неточной.',
            'На маршруте к прогулочной площадке есть две калитки. Летом открыты обе, а в холодное время года чаще пользуются той, возле которой убирают снег.',
            'На кухне чистые бокалы ставят вниз донышком на сухую ткань. У закрытого шкафа их можно переложить чуть позже, когда испарятся последние капли.',
        ),
        ('ru', 'narrative'): (
            'Аня нашла возле дорожки крошечное зеркало. На стекле стояло число двадцать три, написанное мелом, но ни одна соседняя дверь не имела такого номера.',
            'Клетку вынесли на солнце сразу после дождя. Птица долго сидела неподвижно, а потом прыгнула на край и сбросила с решётки последнюю каплю.',
            'После первого звонка в учительской погас свет. Из коридора кто-то предложил принести фонарь, но нужная коробка оказалась запертой.',
            'Дед закатал рукава и попробовал повернуть кран. Когда вода пошла, во дворе на удивление перестали скрипеть подвешенные качели.',
            'В шкафчике за стеклом стояла чёрная игрушечная лодка. Петя помнил, что модель была красной, и до утра пытался понять, кому её отдали.',
        ),
        ('en', 'ordinary'): (
            'Mark the spare keys with numbered tags before you place them on the hooks. When the office is shut, only the person on duty should borrow a key from the middle rail.',
            'Tools with short wooden handles fit into the slanted rack. Put the longest handle toward the wall, because the nearer opening has less room above it.',
            'After a meeting, the folding screen can be stored behind the row of stools. Turn both supports inward first so that the next group can move the screen without catching a leg.',
            'The visitor vouchers are distributed at the beginning of each month. A voucher from one month may still be used during the following two days.',
            'Wrap the larger dishes in two layers of plain paper. When you pack them into a crate, put their rims against the long side and leave room between the two stacks.',
        ),
        ('en', 'narrative'): (
            'A woman with dusty boots walked past the station at dawn. Her red bicycle followed behind on an empty trailer, its rear wheel turning slowly in the wind.',
            'He held the last page close to the candle before he read it. On the opposite wall the shadow of a cut paper bird grew larger.',
            'When Paul removed the loose tile, he found five blue beads lined up beneath it. There was room for a sixth, and the dust showed where it had been.',
            'A torn cloth slipped out of the opening above the stairs. Alice took a basket to catch it, unaware that someone on the landing was holding the other end.',
            'An enormous bowl was waiting on the folding table. Beth approached it quietly and realized that the sound she heard was coming from inside the chair instead.',
        ),
        ('code', 'code'): (
            'def replace_boundary(items, first, final):\n    if len(items) < 2:\n        return [first, final]\n    return [first, *items[1:-1], final]\n',
            'def known_labels(entries, allowed):\n    allowed = set(allowed)\n    return [label for label in entries if label in allowed]\n',
            'def remove_empty_rows(grid):\n    return [row for row in grid if any(value is not None for value in row)]\n',
            'def edge_distance(value, lower, upper):\n    if not lower <= value <= upper:\n        raise ValueError("outside interval")\n    return min(value - lower, upper - value)\n',
            'def preserve_order(*parts):\n    values = {}\n    for part in parts:\n        for item in part:\n            values[item] = None\n    return list(values)\n',
        ),
    },
}


def _build(bank, split, purpose):
    return tuple(
        LanguageCase(f'698-{purpose}-{split}-{language}-{category}-{index:02d}',
                     f'698-{purpose}-{split}-{language}-{category}-{index:02d}',
                     language, category, value)
        for (language, category), entries in bank[split].items()
        for index, value in enumerate(entries)
    )


def language_cases(split, tokenizer):
    current = _build(_LANGUAGE, split, 'ce')
    if any(not 0 < len(tokenizer.encode_user_text(row.text)) < 256 for row in current):
        raise ValueError('An independent language passage exceeds the frozen evaluation geometry')
    return current


def generation_cases(split, tokenizer, prefix_tokens=32):
    current = _build(_CONTINUATION, split, 'generation')
    prefixes = {tuple(tokenizer.encode_user_text(row.text)[:prefix_tokens]) for row in current}
    if len(current) != 64 or len(prefixes) != 64 or () in prefixes:
        raise ValueError('The independent generation panel must contain 64 distinct nonempty prefixes')
    return current


def audit_natural(tokenizer, prefix_tokens=32):
    from training import m695_language, m696_language, m697_language
    from training.m69_grounding import _words

    previous = {_words(row.text) for module in (m695_language, m696_language, m697_language)
                for split in ('dev', 'test') for row in module.build_language_cases(tokenizer, split)}
    panels = {split: {'ce': language_cases(split, tokenizer),
                      'generation': generation_cases(split, tokenizer, prefix_tokens)}
              for split in ('dev', 'holdout')}
    texts, receipts = set(previous), {}
    for split, sets in panels.items():
        receipts[split] = {}
        for name, rows in sets.items():
            current = {_words(row.text) for row in rows}
            if current & texts or len(current) != len(rows):
                raise ValueError('An authored language case duplicates another panel')
            texts.update(current)
            receipts[split][name] = {'cases': len(rows), 'source_families': len({row.source for row in rows}),
                                     'exact_normalized_overlap': 0}
    return receipts
