# Alice V2

**Experimental Modular Language Model**

[English](README.md) | **Русский**

[![Лицензия MIT](https://img.shields.io/badge/license-MIT-28a745.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](pyproject.toml)
[![CPU tests](https://github.com/XRedMzK/Alice-v2/actions/workflows/tests.yml/badge.svg)](https://github.com/XRedMzK/Alice-v2/actions/workflows/tests.yml)

Экспериментальная локальная архитектура языковой модели, объединяющая рекуррентное
внимание, групповое внимание и модульные исследовательские механизмы нейронной памяти.

Это **публикация исходного кода**. Обученные веса и обученный tokenizer-артефакт
не прилагаются. Быстрый запуск использует маленькую модель со случайными весами
на CPU. Её вывод не доказывает владение языком или способность вести диалог.

[Быстрый запуск](#быстрый-запуск) · [Архитектура](#архитектура) ·
[Память](#система-памяти) · [Документация API](docs/API.md) ·
[Результаты исследований M6.9–M9](research/m6_9-m9/README.md) ·
[Участие](CONTRIBUTING.md)

## Возможности

- Собственный decoder на PyTorch: Kimi Delta Attention (KDA), grouped-query
  attention (GQA), SwiGLU, RMSNorm и Block Attention Residuals.
- Переносимый дифференцируемый reference backend для CPU; опциональная интеграция
  CUDA через FLA.
- Ограниченная авторегрессионная генерация: EOS/STOP, sampling, отмена,
  явный список допустимых token IDs и интерфейс tokenizer, предоставленного пользователем.
- Универсальное конечное CLM-обучение: окна внутри документа, AdamW, warmup,
  clipping, gradient accumulation, опциональный BF16, атомарное сохранение и Resume.
- Отдельные экспериментальные gated Bridge, ассоциативный банк и быстрая память
  с подтверждёнными событиями, областями владельцев и версионируемыми контрактами.
- CPU-тесты на специально созданных искусственных примерах, без предобученных
  ресурсов и внешних сервисов генерации.

## Архитектура

Конфигурация по умолчанию задаёт **137 942 672 параметра**, 16 decoder layers,
hidden size 768, **12 KDA + 4 GQA** и словарь из 32 768 позиций. Тест сверяет
расчётное число параметров с реальным экземпляром на meta device PyTorch.

```mermaid
flowchart LR
    T[Входные token IDs] --> E[Embedding]
    E --> D
    subgraph D[16 decoder layers]
        R[RMSNorm и Block Attention Residuals]
        R --> A[KDA ×12 / GQA ×4]
        A --> S[SwiGLU и RMSNorm]
        S --> R
    end
    D --> N[Финальная нормализация]
    N --> H[Связанная LM head]
    M[Экспериментальные W_mem / W_fast] --> B[Экспериментальный gated W_bridge]
    B -. авторизованные дельты в hooks 4 и 10 .-> D
```

Петля обозначает смешивание источников по глубине, а не дополнительную
рекуррентность по токенам. KDA ведёт собственное рекуррентное состояние внутри
каждого forward. Индексы hooks начинаются с нуля. Параметры Core независимы от
параметров Bridge и памяти.

Alice объединяет известные алгоритмы и не заявляет авторство этих идей.
Адаптированный reference-код FLA сохраняет атрибуцию MIT. Подробности:
[архитектура](docs/ARCHITECTURE.md), [уведомления](NOTICE.md),
[лицензии сторонних компонентов](THIRD_PARTY_LICENSES.md).

## Установка

Требуется Python 3.12 или новее. Вариант с CPU reference backend:

```bash
git clone https://github.com/XRedMzK/Alice-v2.git
cd Alice-v2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

Последняя команда использует уже установленный совместимый CPU Torch.
Для CUDA выберите подходящую официальную сборку PyTorch и прочитайте
[инструкцию установки](docs/INSTALLATION.md). CUDA kernels опциональны;
CPU CI не подтверждает их численную корректность. Модельные веса автоматически
не загружаются.

## Быстрый запуск

Посмотреть полную конфигурацию без выделения памяти под веса, затем запустить
маленькую CPU-модель:

```bash
alice info
alice smoke
python examples/minimal_core.py
```

Пример прямого использования:

```python
import torch
from alice.native import AliceNativeCore, NativeConfig

config = NativeConfig(
    vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=4, num_attention_heads=2,
    num_key_value_heads=1, head_dim=16, backend="reference",
    max_position_embeddings=64, block_size=4, bridge_layers=(1, 3),
)
model = AliceNativeCore(config).eval()  # случайные веса
with torch.inference_mode():
    logits = model(torch.tensor([[1, 11, 12]], dtype=torch.long))
print(logits.shape)  # torch.Size([1, 3, 64])
```

Обычный вызов `AliceNativeCore(NativeConfig())` создаёт полную модель.
Маленький пример использует другую конфигурацию для недорогой проверки.

Справка CLI: `python -m alice --help`. Команда `generate` принимает собственные
совместимые config, tokenizer и чистый тензорный `state_dict`. Обученные артефакты
этим релизом не предоставляются; см. [API](docs/API.md).

## Структура проекта

```text
alice/
  native/       Конфигурация, KDA/GQA Core, reference-математика, генерация, tokenizer API
  bridge/       Отдельное gated cross-attention и семантические проекции
  memory/       Ассоциативные/быстрые банки, области доступа, сохранение и Reader
  runtime/      Локальная доверенная сессия
  cli.py        Информация, CPU-проверка и генерация с артефактами пользователя
training/       Универсальный CLM engine, атомарные checkpoints и NVML telemetry
examples/       Специально созданные искусственные CPU-примеры
tests/          Независимые CPU-тесты
docs/           Архитектура, память, установка, разработка и API
licenses/       Применимые тексты сторонних лицензий
```

## Система памяти

`W_core`, `W_bridge`, `W_mem`, `W_fast` независимы. Reader проверяет права до
чтения банков. Быстрая запись требует доверенного подтверждённого события.
Области agent, public и user задаются явно. Сохранение проверяет tensor shapes,
версии, идентификатор Core и semantic ABI.

Модули предоставляют экспериментальный нейронный путь в скрытые состояния Core,
но **не дают обученный семантический Recall** сразу после установки.
Изменение Core или semantic encoder требует проверки совместимости; могут
понадобиться новые веса Bridge и повторное кодирование банков. Обычный вызов
работает без Reader. Локальная authority задаёт границу доверия приложения;
это не защищённый многопользовательский сервис. См. [контракты памяти](docs/MEMORY.md).

## Разработка

Training API принимает последовательности токенов, предоставленные и контролируемые
пользователем. В нём нет адаптеров сбора и готовых коллекций текста. Независимые
документы размещаются в разных строках batch; междокументный packing не реализован.
Checkpoint содержит optimizer, RNG и cursor; загрузка использует ограниченный режим.

```bash
python examples/checkpoint_resume.py
python examples/memory_tensors.py
```

Примеры используют маленькие искусственные входы и временные файлы.
Контракты и ограничения описаны в [разработке](docs/DEVELOPMENT.md) и [API](docs/API.md).

## Тестирование

```bash
python -m pytest -q
python -m alice smoke
python -m build
```

CPU-тесты проверяют число параметров, причинность, изоляцию batch, градиенты,
границы генерации, буквальные управляющие строки tokenizer, точный Resume,
авторизацию, сохранение и совместимость памяти. Они не устанавливают качество
полной модели, эквивалентность CUDA или способность к Recall на естественном языке.

## Дальнейшая работа

- Расширение воспроизводимых численных тестов оптимизированных backend.
- Улучшение пошаговой генерации с сохранением соответствия reference.
- Развитие документированных интерфейсов выравнивания памяти и инструментов оценки.
- Поддержка понятных примеров, контрактов совместимости и воспроизводимости.

Это направления разработки, а не готовые возможности или обещание публикации
обученной модели.

## Лицензия

Оригинальный код Alice V2 выпускается под [MIT License](LICENSE).
Сторонний код и зависимости сохраняют собственные условия:
[NOTICE.md](NOTICE.md), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md),
[licenses/](licenses/).

## Участие

Сообщения об ошибках и небольшие целевые pull requests приветствуются.
Перед отправкой прочитайте [CONTRIBUTING.md](CONTRIBUTING.md),
а перед сообщением об уязвимости — [SECURITY.md](SECURITY.md).
