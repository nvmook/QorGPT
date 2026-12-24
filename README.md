# QorGPT — Luna 0.1.0

QorGPT — проект обучения собственной маленькой языковой модели с нуля. Luna 0.1.0 — decoder-only модель в стиле Llama для русского и английского языков в формате ChatML. Это собственные веса, а не обёртка над API.

**Статус:** код pipeline. Веса ещё не обучены, качество не измерено.

## Архитектура
100 685 568 параметров (связанные веса; без связывания — 113 268 480). Словарь 16 384, dim 768, 14 слоёв, 12 голов / 4 KV-головы, FFN 2048 (SwiGLU), контекст 1024, RoPE, RMSNorm. Подробнее: [docs/architecture.md](docs/architecture.md).

## Данные
Pretraining 300M токенов: FineWeb-Edu 60% и русская Википедия 40% (по токенам). SFT: smol-smoltalk, ru_turbo_saiga, ru_turbo_alpaca. Лицензии: [docs/datasets.md](docs/datasets.md).

## Оборудование
Kaggle 2× T4 (16 GB), работает и на одной GPU. Нужен интернет. Время обучения не измерено: оцените по `tok/s` в логе (300M / tok/s = секунды pretraining).

## Запуск на Kaggle
1. Создайте на GitHub репозиторий и загрузите проект:
   `git init && git add . && git commit -m "Luna 0.1.0" && git branch -M main && git remote add origin https://github.com/OWNER/QorGPT.git && git push -u origin main`
2. Создайте fine-grained token: только этот репозиторий, **Contents: Read and write**.
3. В Kaggle импортируйте `kaggle/luna_training.ipynb`; включите GPU T4 x2 и Internet; добавьте Secrets `GITHUB_TOKEN`, `GITHUB_REPO`.
4. Run All с `SMOKE = True` (крошечная модель, проверка всех этапов, без публикации).
5. Поставьте `SMOKE = False` и Run All (или Save Version → Save & Run All).

Подробнее о продолжении после обрыва: [docs/training.md](docs/training.md).

## Локально
    pip install -r requirements.txt
    pytest
    QORGPT_SMOKE=1 python scripts/train_tokenizer.py
    QORGPT_SMOKE=1 python scripts/prepare_data.py
    QORGPT_SMOKE=1 python scripts/pretrain.py
    QORGPT_SMOKE=1 python scripts/sft.py

## Inference и ChatML
    python scripts/chat.py --model luna-0.1.0.pt --tokenizer tokenizer.model
    llama-cli -m luna-0.1.0-q8_0.gguf -cnv

```
<|im_start|>system
Ты полезный ассистент.<|im_end|>
<|im_start|>user
Привет!<|im_end|>
<|im_start|>assistant
```
См. [docs/inference.md](docs/inference.md).

## Релизы
Страница Releases вашего репозитория (`/releases`). Релиз `v0.1.0` появится после успешного обучения и проверки.

## Ограничения
100M параметров и 300M токенов — очень мало. Ожидайте фактические ошибки, выдумки, слабые математику и код, потерю нити. Фильтров безопасности нет. Контекст 1024 токена.

## Лицензии
Код — MIT. Права на распространение и коммерческое использование **весов** не проверены; изучите docs/datasets.md до публикации.

## Обучение через GitHub Actions
1. Kaggle: подтвердите телефон; Settings → API → создайте legacy key (скачается `kaggle.json`).
2. GitHub: Settings → Secrets and variables → Actions → секрет `KAGGLE_JSON` с содержимым файла `{"username":"...","key":"..."}`.
3. Actions → **Check** (тесты и пробный pipeline на CPU) должен быть зелёным.
4. Actions → **Train Luna** → Run workflow → `smoke`, затем `full`.

Workflow отправляет код в приватный Kaggle-kernel (T4 x2), ждёт, при необходимости запускает следующую сессию и публикует релиз встроенным токеном GitHub. Отдельный Personal Access Token не нужен, на Kaggle он не передаётся.
В приватном репозитории ожидание расходует минуты Actions (полное обучение может израсходовать заметную часть бесплатного лимита); в публичном стандартные раннеры бесплатны. Действует недельная квота GPU Kaggle.
