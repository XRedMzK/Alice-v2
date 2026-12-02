# Alice V2 · M6.5.2 и M6.9

> Пути к локальным артефактам приведены для сверки с исходными прогонами. Для команд воспроизведения нужны совместимые веса и данные эксперимента. См. [состав публикации](../README.md).

22 ноября 2026, МСК. Исходный commit `5c9f3738e2682ae16bb37575f4a11f26b7f33fc4` (`main`, M6.8). Предыдущие этапы в локальной истории: M6.7 `6cd908a34`, M6.5.2 `d3aa55b93`. Перед началом tracked-файлы были чистыми. Четыре группы уже существовавших untracked-файлов относятся к исследованию human dataset.

## Исходное состояние

| Артефакт | Проверенная роль |
| --- | --- |
| `data/m6_5_2/kda-diagnosis-v1/fixed-fresh-A-seed6505.pt` | Оригинальные фиксированные веса диагностики, SHA256 `41fdf438acd540d0e15802a23c0eff166d4044d4dd159f82969b0dcece31127c` |
| `experiments/m6_7/A400-B-WSD-v1/rolling/targets-999999976-8676ea0f09.pt` | Финальный source M6.7, SHA256 `8ce52da6601581cd682ba2c918592d2d714be2c5739303d754f6a3e9a49e042a`. Также присутствуют ранний rolling `targets-999999976-59ba2fb671.pt`, семь milestone и gate-after-first-step |
| `experiments/m6_8/final-lr10-v1/targets-343009-566aa9ea.pt` | Выбранный baseline M6.9. Свежий SHA256 `510e878f68a5236c26b00f379c90565d3f061830abd5f774c4050561a1466ba6` совпал с манифестом M6.8 |
| Остальные M6.8 | Половинный `targets-171504-fc36f4fc.pt`, LR-пилоты `targets-100000-3eee6023.pt` и `targets-100000-2f11a151.pt`, EOS sanity `targets-26-598e4c6e.pt` и `targets-4550-cbae10f1.pt`, GPU resume controls `targets-345-a875a987.pt`, `targets-493-d8f5308c.pt` и `resume-branch/targets-493-79d8b65c.pt`. Последние два использовались для проверки совпадения полного состояния при resume |
| Tokenizer | `models/m3_tokenizer/tokenizer.json`, BPE32768, свежий SHA256 `e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc` |

Конфигурация модели A из `training/m52_models.py` задаёт 137 942 672 параметра, 16 слоёв (12 KDA и 4 GQA), `d_model=768`, Block AttnRes и связанный LM head. Кандидат M6.8 (`../configs/m6_8/candidate_manifest_v1.json`), план final-lr10 (`../configs/m6_8/final-lr10-v1.json`), GPU resume control (`evidence/m6_8/GPU_resume_gate_v1.json`).

Прежние протоколы сопоставления — `scripts/m68_final_test.py`, `training/m68_evaluation.py`, `configs/m6_8/final_test_protocol_v1.json` и `configs/m6_4/eval_plan_v2.json`. В M6.8 осталась рекомендация для M6.9 по counterfactual grounding и языковому replay. Отдельного более позднего плана M6.9 в дереве не было. Исторический M3.2 проверял COPY, NOT и REVERSE, а также ограниченный перенос на естественный язык. M6.5.2 (`M6_5_2_NUMERICAL_DIAGNOSIS_AND_COMPARISON.md`), M6.7 (`M6_7_LARGE_SCALE_PRETRAINING_REPORT.md`), M6.8 (`M6_8_INFERENCE_EOS_POSTTRAIN_REPORT.md`), M3.2 (`M3_2_INPUT_GROUNDING_REPORT.md`).

Публичный source-only 1.0.0 соответствует отдельному commit `1fe12bf7d7e7cafd7e5d1bda5c1872064a649cd6`. `git ls-remote` показал `main` без опубликованных тегов. Локальный package называется `alice-training-engine` 0.1.0 и содержит 170 файлов `training/`, публичный `alice-v2` 1.0.0 — четыре. В публичном дереве есть самостоятельная CPU-команда `alice smoke` и `alice/native/reference.py`. Локальный CLI принимает `--prompt`, а дополнительные каталоги содержат экспериментальные модели, конфигурации, источники и отчёты. Опциональная FLA в обоих деревьях указывает на один и тот же commit. [Публичный commit 1.0.0](https://github.com/XRedMzK/Alice-v2/commit/1fe12bf7d7e7cafd7e5d1bda5c1872064a649cd6).

Работа шла в `.venv` с Python 3.12.3, PyTorch `2.11.0+cu128`, CUDA runtime 12.8, Triton 3.6.0, Tokenizers 0.22.1 и Transformers 5.6.2. Установленная FLA 0.6.0 соответствует commit `f2ca71c0afb3254b564471e152e73ba5d1cddcaa` из `direct_url.json`. RTX 5090, 32 607 MiB памяти по `nvidia-smi`, драйвер 595.99.02, power limit 400 W.

## Численная согласованность M6.5.2

**FAIL, открыт** для исторического mixed dispatch. CUDA-контроль с исходными весами и `seed=6505` вернул NRMS `0.06859344` на T31 против T65. При FP32 только в KDA получилось `0.03996344` при прежней записи `0.0400307`. Прежний потолок `0.03` сохранён. Исходный допуск (`evidence/m6_5/ddn_plan_v3/numerical_preregistration_v1.json`), новый CUDA receipt (`../experiments/m6_9/kda-reproduction-v1/result.json`).

| Длина | Chunk vs fused recurrent, финальные BF16 logits | BF16 chunk vs reference, сырой KDA output / конечное состояние | BF16 fused recurrent vs reference, сырой KDA output / конечное состояние |
| ---: | ---: | ---: | ---: |
| 32 | 0.067783 | 0.004532 / 0.003922 | 0.001658 / 0.00000256 |
| 63 | 0.067720 | 0.004633 / 0.004022 | 0.001658 / 0.00000388 |
| 64 | 0.067806 | 0.004636 / 0.004083 | 0.001656 / 0.00000392 |
| 65 | 0.067875 | 0.004648 / 0.004015 | 0.001657 / 0.00000394 |
| 66 | 0.067898 | 0.004658 / 0.004004 | 0.001658 / 0.00000399 |
| 128 | 0.069486 | 0.004807 / 0.004130 | 0.001658 / 0.00000510 |
| 256 | 0.070249 | 0.004846 / 0.004159 | 0.001655 / 0.00000592 |

С одинаковыми подготовленными входами независимая последовательная FP32-рекурсия с ненулевым начальным состоянием подтверждает близкую формулу и порядок обновления state. BF16 raw chunk backward для Q/K/V, decay и beta прошёл на всех длинах, max NRMS `0.005116`. Установленный fused recurrent backward отсутствует. Strict FP32 raw output chunk остаётся вне допуска на всех длинах (`0.001355–0.001498` NRMS), fused recurrent достигает `1.9e-6–5.0e-6`. Формат состояния FLA `V×K` учтён.

Первое отличие полного Core — `layers.0.mixer` с NRMS `0.00541511`. Первый выход за порог — `layers.4.mixer`. До recurrence BF16 `f_proj` и `g_proj` зависят от формы GEMM. На первом слое исторические Q/K/V, short convolution и beta совпали, а FP32 decay/gate и beta выдержали независимый контроль. Внутри recurrence chunk сохраняет Q/K и промежуточные вычисления в activation dtype. Fused recurrent выполняет L2-нормализацию и обновляет state в FP32. Простой переход на FP32 buffers оставляет в chunk Triton `tl.dot` с TF32, независимо от PyTorch-флага. Диагностика локализует различие численных путей. Вклад каждого последующего GEMM, norm и AttnRes в полный BF16 остаток отдельно не измерен. Компонентная диагностика и разбор FLA (`M6_5_2_NUMERICAL_DIAGNOSIS_AND_COMPARISON.md`).

Отдельная CUDA-абляция подтвердила причину strict FP32 остатка. Три процесса получили одни и те же сохранённые FP32 Q/K/V, g, beta и state и одинаковые параметры запуска используемых Triton kernels. Сначала изменён `TRITON_F32_DEFAULT` на IEEE. Затем дополнительно выставлен `SOLVE_TRIL_DOT_PRECISION=ieee` для triangular solve через process-local флаг импортированного установленного модуля FLA. При IEEE на обоих уровнях прошёл исходный strict `atol/rtol` для сырого output и state на T65 и T128. Это контроль двух точек с FP32 operands. В production FLA и исходном BF16 контракте продолжают действовать прежние правила. TF32 (`../experiments/m6_9/kda-tf32-attribution-v1/default.json`), IEEE default (`../experiments/m6_9/kda-tf32-attribution-v1/ieee-default.json`), IEEE default и solve (`../experiments/m6_9/kda-tf32-attribution-v1/ieee-both.json`), скрипт контроля (`../.scratch/m69-tf32/probe.py`).

| FP32 chunk vs reference | T65 output / state NRMS | T128 output / state NRMS | Strict output / state |
| --- | ---: | ---: | --- |
| Установленный TF32 | 0.001460 / 0.001106 | 0.001493 / 0.001103 | FAIL / FAIL |
| Default IEEE, solve TF32 | 0.0001193 / 0.0001562 | 0.0001304 / 0.0001657 | PASS / FAIL |
| Default и solve IEEE | 0.000002663 / 0.000003630 | 0.000003638 / 0.000004653 | PASS / PASS |

Причинный контроль при изменении будущего на той же форме дал NRMS `0`. На свежих исторических весах BF16 chunk на всех длинах оставил до `0.062666` префиксного дрейфа и `0.046332` при сравнении B1 с исходным B2. Для энергосберегающего варианта BF16 с одной только FP32 KDA предел также превышен (`0.030039` на T31/65 и `0.033824` на T128/256). Вариант с пересчётом полного префикса, chunk и FP32 по всему Core, выдержал прежний forward-предел на всех проверенных префиксах (max `0.001228`) и на B1/B2 (`0.001254`). Эта измеренная опция для исторических весов доступна через `full_prefix(..., dispatch='chunk', precision='fp32')`.

**PASS** для ограниченного BF16 chunk маршрута с фактическим M6.8 checkpoint. Максимальный same-chunk префиксный NRMS `0.012896`, chunk/recurrent на одной длине `0.008976–0.013633`. Causal check в `B16×T256` и изоляция второй строки при изменении первой той же формы дали `0`. В `B16×T256` логиты train/eval совпали побитово, все 364 тензора градиентов конечны, градиенты Q/K/V, gates, beta, `A_log` и `dt_bias` ненулевые. Это разрешило короткий эксперимент M6.9 в том же BF16 chunk маршруте. Допуск на фактическом checkpoint (`../experiments/m6_9/kda-qualified-m68-v1/result.json`), [регрессии dispatch](../tests/test_m69_kda_dispatch.py).

## Методика M6.9

**Train / dev / holdout** содержат 3584 / 56 / 112 заданий RU и EN. В каждой группе проверяются извлечение, перестановка значений, перестановка порядка записей, неподтверждённый отвлекающий факт, отсутствие ключа, развёрнутый ответ и запрос второго ключа. Проверен нулевой overlap промптов, связок ключ–значение (включая ложные архивные записи) и непрозрачных идентификаторов между split. Обычные имена и значения как отдельные элементы намеренно общие, что проверяет композиционное обобщение. Holdout содержит 16 групп, поэтому его 112 строк коррелированы внутри групп. Аудит split (`../experiments/m6_9/split-audit-v1.json`), [генератор и scoring](../training/m69_grounding.py).

Grounding оценивается свободным greedy decode по всему обычному словарю, до EOS, STOP или 24 новых токенов. Exact требует буквального ответа с учётом формата. Full answer нормализует регистр, пунктуацию и пробелы с сохранением полного ответа. Value accuracy оценивает извлечение самого значения. Отдельно учитываются первое слово, выбор значения соседнего ключа, архивный отвлекающий факт и отсутствие записи. Teacher-forced токены, ранги и CE сохраняются отдельно от свободной генерации.

Пилот заранее ограничен 128 обновлениями `B16×T256`, LR `1e-5`, BF16 с FP32 весами и loss, AdamW с новым состоянием. В каждом batch две полные grounding-группы плюс один document-local CLM и один прежний conversational sample из M6.8 train. Вес средних по источникам `0.7 / 0.2 / 0.1`. Супервизия grounding закрывает пользовательский префикс и включает EOS. Подготовка проверила 50 514 целевых токенов, включая 9 408 grounding, 32 173 CLM и 8 933 assistant replay. У Core выключены Bridge и Memory, а на inference весь префикс пересчитывается через BF16 chunk. [Пороги и бюджет пилота](../configs/m6_9/pilot_protocol_v1.json), CPU-план (`../experiments/m6_9/pilot-preflight-v2/plan.json`).

## Воспроизведение M6.8 и пилот

**PASS** для baseline с копией архивного M6.8 Triton cache. Совпали все 64 генерации на прежнем oracle-наборе, включая ID каждого токена, причины остановки и оценки. Воспроизведены RU, EN, CODE, narrative и macro CE. Исходный тест oracle включает 32 промпта, каждый прогонялся в greedy и seeded top-p.

Первый baseline с копией общего `.cache/triton` дал 50/64 совпадающих генераций, EOS `62/64` и macro CE `2.17548805` вместо `2.17548632`; exact и first-word сохранились. В тех же промптах различались уже первые логиты. Между копиями кэшей разошлись победившие Triton-конфигурации на нескольких одинаковых autotune keys. Например, BF16 inter-solve выбрал 1 и 4 warps, а chunk state kernel выбрал BV32 и BV64. В сравнительных прогонах использована копия архивного кэша M6.8 и его runtime paths. Оригинальные кэши и отчёты использовались как источники для чтения. Первый baseline (`../experiments/m6_9/baseline-v1/result.json`), точное воспроизведение (`../experiments/m6_9/baseline-v2/result.json`).

**PASS** по выполнению тренировочного протокола. Пилот обработал 1 792 уникальных grounding-примера, 128 CLM и 128 предыдущих assistant-примеров за 128 обновлений. Учтены 50 514 supervised labels, из них 1 928 EOS, и 191 901 непустая позиция из 524 288 обработанных с padding. Model-only checkpoint для сравнительной оценки сохранён отдельно с SHA256 `d6c3b211578c70d26b903faa9ed9c4da9661c34824795407879b11627dbc1cf3`. Ресурсы и checkpoint receipt (`../experiments/m6_9/pilot-v1/result.json`), реально исполненный план (`../experiments/m6_9/pilot-v1/plan.json`).

| Прежние панели M6.8 | Baseline | Пилот | Изменение |
| --- | ---: | ---: | ---: |
| EOS | 63/64 | 62/64 | −1, −1.56 п.п. |
| Exact по прежнему scoring | 2/64 | 39/64 | +37, +57.81 п.п. |
| Fact first-word | 6/48 | 41/48 | +35, +72.92 п.п. |
| Обе версии counterfactual exact | 0/24 | 18/24 | +18, +75.00 п.п. |
| Math exact | 0/12 | 0/12 | 0 |
| Code exact | 0/4 | 0/4 | 0 |
| Macro CE | 2.175486 | 2.176887 | +0.001401 |
| RU CE | 2.159447 | 2.161631 | +0.002184 |
| EN CE | 2.506512 | 2.508249 | +0.001737 |
| CODE CE | 1.860500 | 1.860781 | +0.000280 |
| Narrative CE | 2.448461 | 2.452615 | +0.004154 |
| Independent EN CE | 2.638363 | 2.638563 | +0.000199 |
| Independent RU CE | 1.655921 | 1.659394 | +0.003473 |

Все 39 точных попаданий пилота на прежней панели относятся к фактам. Два ответа на один EN context prompt достигли лимита в 96 токенов и дали 175 повторных fourgram positions. Вся прежняя oracle-панель дала `0.18526 → 0.57329` по доле повторов при её исходной агрегирующей формуле. Проверка отдельно измеряет продолжение narrative и реального текста. Старый oracle после пилота (`../experiments/m6_9/pilot-eval-v1/pilot/m68-final-summary.json`), validation CE после пилота (`../experiments/m6_9/pilot-eval-v1/pilot/language-summary.json`).

На dev нормализованный полный ответ вырос с `1/56` до `35/56`, значение и первое слово с `1/48` до `27/48`, верный отказ с `0/8` до `8/8`. Обе версии при подмене значений верны в `1/8` групп против `0/8`. При перестановке записей и при добавлении отвлекающей записи стало `5/8` против `0/8`. Смена запрошенного ключа оставила строгий парный результат `0/8`, а ошибок выбора значения соседнего ключа стало `21/56` вместо `6/56`. Dev baseline (`../experiments/m6_9/baseline-v2/baseline/development-summary.json`), Dev пилота (`../experiments/m6_9/pilot-eval-v1/pilot/development-summary.json`).

В dev число случаев с первой неверной BPE-позицией снизилось с 52 до 19, преждевременный EOS с 4 до 0. При смене запроса с Ады на Бориса в неизменной паре записей пилот дважды выдал `сокол` (`[349,26913,2]`). Для Бориса эталон `синий фонарь` начинается с `[349,1197,…]`. Правильный первый BPE `349` имеет rank 1 при teacher forcing, а ошибка привязки начинается на позиции 1. Dev токены, ранги и расшифровка (`../experiments/m6_9/pilot-eval-v1/pilot/development.jsonl`).

### Связность текста

На восьми frozen narrative samples средняя доля повторных 4-грамм `0.16798 → 0.14791` (−2.01 п.п.), на четырёх продолжениях реального текста `0.33602 → 0.28226` (−5.38 п.п.). В слепой оценке 12 пар один независимый рецензент предпочёл baseline в одном случае, пилот в одном, на 10 поставил одинаковые баллы. Максимальный балл `2/12 → 3/12`, пригодный хотя бы частично результат `8/12 → 7/12`. Все четыре продолжения реального текста получили одинаковые баллы до и после, в трёх случаях `0/2`. Этот малый обзор показывает сохранение части связности и остаточные повторы. Слепые оценки после раскрытия (`../experiments/m6_9/continuation-blind-result-v1.json`).

## Независимый holdout и решение

**PASS** по всем 15 зафиксированным условиям dev, holdout и сохранения качества. Оба checkpoint, tokenizer, код оценки и генератор зафиксированы до первой генерации holdout. Его результаты не использованы для настройки данных, LR или выбора checkpoint. Freeze (`../experiments/m6_9/holdout-v1/holdout-freeze.json`), сравнение со всеми порогами (`../experiments/m6_9/comparison-v1.json`).

| Независимый holdout | Baseline | Пилот | Изменение |
| --- | ---: | ---: | ---: |
| EOS | 100/112 | 112/112 | +10.71 п.п. |
| Exact | 0/112 | 77/112 | +68.75 п.п. |
| Полный нормализованный ответ | 2/112 | 77/112 | +66.96 п.п. |
| Полное значение факта | 2/96 | 61/96 | +61.46 п.п. |
| Первое слово факта | 2/96 | 61/96 | +61.46 п.п. |
| Значение для нового непрозрачного ID | 1/48 | 25/48 | +50.00 п.п. |
| Значение для известного имени с новой привязкой | 1/48 | 36/48 | +72.92 п.п. |
| Верный ответ при отсутствии факта | 0/16 | 16/16 | +100.00 п.п. |
| Извлечено значение соседнего ключа | 7/112 | 31/112 | +21.43 п.п. ошибок |
| Извлечено неподтверждённое архивное значение | 0/16 | 0/16 | 0 |
| Обе версии после подмены значений верны | 0/16 | 5/16 | +31.25 п.п. |
| Обе версии после перестановки записей верны | 0/16 | 11/16 | +68.75 п.п. |
| Обе версии с добавленным отвлекающим фактом верны | 0/16 | 12/16 | +75.00 п.п. |
| Оба ответа верны при смене запрошенного ключа | 0/16 | 1/16 | +6.25 п.п. |
| Teacher-forced CE токенов ответа, без EOS | 2.998495 | 0.193811 | −2.804684 нат |

Полных ответов после пилота `40/56` на RU и `37/56` на EN. Ошибки на первом BPE-токене уменьшились `109 → 35`, преждевременный EOS `3 → 0`, а первый эталонный токен при teacher forcing получил rank 1 в `77/112` случаев против `0/112`. Для каждого примера сохранены позиции ошибок, BPE IDs, EOS и ранги эталонных токенов. Токены baseline (`../experiments/m6_9/holdout-v1/baseline/holdout.jsonl`), токены пилота (`../experiments/m6_9/holdout-v1/pilot/holdout.jsonl`).

**FAIL** для надёжной привязки по ключу. При замене только запрашиваемого ключа пилот ответил верно в `4/16` отдельных cases и выбрал значение другого ключа в `11/16`. На holdout основная ошибка сменилась с ответа посторонним текстом на извлечение правдоподобного, но неверно привязанного значения. **Гипотеза** по распределению обучения состоит в том, что шесть из семи вариантов повторяют основной логический ключ или задают отказ при его отсутствии, а выбор второго ключа встречается в одной строке. Подмена значений и порядок строк балансируются отдельно, поэтому проверка гипотезы требует прямого контраста по запрашиваемому ключу.

**BLOCKED** для масштабирования этой training mixture и для production promotion. Следующий ограниченный эксперимент должен в равных долях запрашивать каждый ключ из одного и того же блока фактов, ставить верный ответ в разные позиции и контролировать число ответов со значением соседнего ключа. Для нового кандидата потребуется новый резервный holdout групп. Численная квалификация для native mixed dispatch остаётся отдельной задачей.

## Файлы

| Файлы | Назначение |
| --- | --- |
| `scripts/m69_kda_numerics.py`, `scripts/m69_kda_qualify.py`, `scripts/m69_kda_timing.py` | Диагностика исходного gate, допуск на фактическом checkpoint и CUDA benchmark |
| `training/m69_grounding.py`, `training/m69_training.py`, `configs/m6_9/pilot_protocol_v1.json` | Генератор, оценка по токенам, ограниченный pilot и план |
| `scripts/m69_evaluate.py`, `scripts/m69_compare.py` | Сопоставимая оценка baseline и пилота, frozen holdout и сравнение метрик |
| `tests/test_m69_kda_dispatch.py`, `tests/test_m69_grounding.py`, `tests/test_m69_training.py` | Регрессии численного маршрута, синтетического split и протокола обучения |
| `docs/M6_9_INPUT_GROUNDING_REPORT.md` | Этот отчёт |

Для старого M6.8 и нового checkpoint обе загрузки выполняют strict state-dict load с проверкой tensor digest. Все новые веса, токены генерации, журналы и receipts лежат локально в `experiments/m6_9/`. Git остался на исходном commit. Настройки Core, токенизатора и текущий training-data pointer доступны по прежним путям.

## Производительность и ресурсный учёт

Изолированный CUDA benchmark M6.8 измеряет `B1`, последний logit, полный префикс без cache state. Значения в мс по CUDA events. Каждому режиму дан прогрев, затем три перемешанных раунда по 11 forward. Latency receipt (`../experiments/m6_9/kda-latency-v1/m68.json`).

| T | Native BF16 | Chunk BF16 | Chunk FP32 |
| ---: | ---: | ---: | ---: |
| 32 | 37.412 | 47.147 | 42.122 |
| 64 | 37.761 | 47.520 | 42.096 |
| 65 | 47.293 | 47.015 | 42.929 |
| 128 | 45.403 | 47.210 | 42.217 |
| 256 | 47.890 | 47.572 | 42.392 |

На T32–64 равномерный BF16 chunk даёт +25.8–26.0% latency и −20.5–20.6% warmed forward capacity относительно native. У единого FP32 chunk на этих длинах +11.5–12.6% latency и −10.3–11.2% capacity. На измеренных длинных префиксах FP32 chunk оказался на 7.0–11.5% быстрее native BF16 по latency при `B1` и последнем logit. Производительность длинного cache decode и batched inference требует отдельных измерений.

На фиксированных весах M6.5.2, для которых численно проверен FP32 fallback, latency native BF16 → chunk FP32 составила `42.983 → 43.422` мс на T32 и `42.132 → 43.650` мс на T64 (`+1.0%` и `+3.6%`). На T65/128/256 разница составила `−14.3% / −9.5% / −14.8%`. Latency receipt исторических весов (`../experiments/m6_9/kda-latency-v1/historical.json`).

| GPU этап | Чистое время процесса, с | Пик памяти, GiB | Энергия платы, Wh | Токены обучения |
| --- | ---: | ---: | ---: | ---: |
| Историческая диагностика KDA | 346.66 | 2.33 allocator | — | 0 |
| Допуск M6.8 KDA | 17.94 | 9.77 allocator | — | 0 |
| CUDA-регрессия dispatch, включая компиляцию | 138.85 | — | — | 0 |
| Первый baseline | 232.86 | 10.23 board | 9.378 | 0 |
| Baseline с архивным cache | 196.63 | 6.19 board | 6.010 | 0 |
| Пилот | 36.70 | 11.19 board, 8.69 allocator | 1.757 | 50 514 |
| Сравнительные панели пилота | 176.42 | 6.29 board | 5.398 | 0 |
| Парный независимый holdout | 122.45 | 2.96 board | 3.576 | 0 |
| Изолированный latency benchmark M6.8 | 39.84 | 2.93 board | 1.024 | 0 |
| Изолированный latency benchmark весов M6.5.2 | 41.01 | 2.90 board | 1.105 | 0 |
| Три TF32/IEEE контроля | 10.89 после импортов | 0.57 allocator | — | 0 |

CUDA events пилота дали 21.609 с на optimizer steps. Время процесса включает загрузку, планирование и сохранение, NVML измерял полную плату в активных окнах. Первый baseline частично пересекался с KDA-контролями, поэтому его энергия включает соседние GPU-процессы и не суммируется как отдельный вклад диагностики. Наблюдаемая VRAM оставалась в пределах 32 ГБ.

## Проверки и воспроизведение

- **PASS** полный CPU `pytest -q`. Прошли 2 793 теста и 88 подтестов за 391.57 с, один CUDA-тест пропущен при скрытой GPU и прошёл отдельно. Для коллекции были нужны прежние локальные `runtime-site` с `mwparserfromhell` и PyArrow. Один повтор коллекции прошёл, но выставленный в запуске `umask 077` изменил права тестовой директории с `0755` на `0700` и вызвал ложное падение проверки permissions. Точечный тест и весь финальный запуск с `umask 022` прошли без изменений исходников. Полный CPU pytest (`../experiments/m6_9/pytest-v3.log`), точечный permissions test (`../experiments/m6_9/pytest-permissions-v1.log`).
- **PASS** CUDA-регрессия dispatch. Два теста проверили переключение на границе T63/64/65/66, численную согласованность chunk, причинность, изоляцию batch и конечный градиент. CUDA pytest (`../experiments/m6_9/kda-cuda-regression-v1/run.log`).
- **PASS** локальный end-to-end smoke в CPU CLI с `--device cpu --prompt 'Проверка связи.' --max-new-tokens 1 --time-limit-s 20`. Подкоманда `smoke` доступна в публичном 1.0.0 и там прошла; локальный интерфейс использует `--prompt`. Публичный checkout также прошёл 44 CPU-теста.
- **PASS** `python -m build` в отдельных source snapshots для локального 0.1.0 и публичного 1.0.0. Получены sdist и wheel. Локальный build log (`../experiments/m6_9/build-local-v1.log`).

Команды этапа используют Python из `.venv`. Baseline с архивным кэшем и обе последующие оценки выполнялись с одной рабочей копией `experiments/m6_8/triton-cache`, а также `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONPATH=data/m6_2/runtime-site:data/m6_1/runtime-site:.` и одним потоком OMP, MKL, OPENBLAS. Копия пилота происходит из того же архива, с прогревом в успешном допуске B16×T256. Ниже путь `*-repeat` обозначает новый каталог воспроизведения.

```bash
.venv/bin/python -B scripts/m69_kda_numerics.py \
  --output experiments/m6_9/kda-repeat/result.json
.venv/bin/python -B scripts/m69_kda_qualify.py --batch 16 --length 256 \
  --output experiments/m6_9/qualification-repeat/result.json
.venv/bin/python -B scripts/m69_evaluate.py --output experiments/m6_9/baseline-repeat
.venv/bin/python -B -m training.m69_training \
  --checkpoint experiments/m6_8/final-lr10-v1/targets-343009-566aa9ea.pt \
  --cuda-qualification experiments/m6_9/qualification-repeat/result.json \
  --output experiments/m6_9/pilot-repeat
.venv/bin/python -B scripts/m69_evaluate.py \
  --checkpoint experiments/m6_9/pilot-repeat/pilot.pt \
  --output experiments/m6_9/pilot-eval-repeat
.venv/bin/python -B scripts/m69_evaluate.py --paired-holdout \
  --checkpoint experiments/m6_9/pilot-repeat/pilot.pt \
  --output experiments/m6_9/holdout-repeat
.venv/bin/python -B scripts/m69_compare.py \
  --baseline experiments/m6_9/baseline-repeat/result.json \
  --pilot experiments/m6_9/pilot-eval-repeat/result.json \
  --holdout experiments/m6_9/holdout-repeat/result.json \
  --output experiments/m6_9/comparison-repeat.json
```
