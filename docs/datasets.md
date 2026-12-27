# Датасеты (Hugging Face используется только для скачивания)

| Датасет | Этап | Лицензия по карточке | Замечания |
|---|---|---|---|
| HuggingFaceFW/fineweb-edu (sample-10BT) | pretrain 45% | ODC-By 1.0 | веб-тексты; нужна атрибуция |
| wikimedia/wikipedia (20231101.ru) | pretrain 30% | CC BY-SA / GFDL | атрибуция, share-alike |
| HuggingFaceFW/fineweb-2 (rus_Cyrl) | pretrain 15% | ODC-By 1.0 | русские веб-тексты; также условия CommonCrawl |
| Nan-Do/code-search-net-python | pretrain 10% | Apache-2.0 | функции из GitHub; лицензии исходных репозиториев различаются |
| flytech/python-codes-25k | SFT | MIT | задачи на Python |
| HuggingFaceTB/smol-smoltalk | SFT | Apache-2.0 | синтетические диалоги |
| IlyaGusev/ru_turbo_saiga | SFT | CC BY 4.0 | сгенерировано ChatGPT |
| IlyaGusev/ru_turbo_alpaca | SFT | CC BY 4.0 | см. ниже |

**Важно.** Карточка ru_turbo_alpaca содержит оговорку: данные получены из gpt-3.5-turbo, условия OpenAI запрещают разрабатывать с их помощью конкурирующие модели. Решите до публикации, использовать ли турбо-датасеты; чтобы исключить, удалите строки из `configs/sft.yaml`.

Лицензии указаны по карточкам на момент подготовки проекта и не являются юридическим заключением.

## Обработка
NFC, удаление управляющих символов, отсев коротких и пустых, дедупликация по SHA1 (точные дубликаты), validation по хешу. доли считаются по токенам train-части. Состав фиксируется в `summary.json`.

SFT: меньший по токенам ответов язык повторяется до равенства; цифры до и после в `summary.json` (`language_balance`). Повторы не добавляют новых знаний.

## Предобучение 2 млрд токенов (configs/pretraining.yaml)

| Источник | Токены | Лицензия по карточке | Замечания |
|---|---|---|---|
| HuggingFaceFW/fineweb-edu | 500M | ODC-By 1.0 | английский веб |
| HuggingFaceFW/fineweb-2 (rus_Cyrl) | 350M | ODC-By 1.0 | русский веб |
| wikimedia/wikipedia (ru) | 200M | CC BY-SA / GFDL | атрибуция, share-alike |
| Nan-Do/code-search-net-python | 40M | Apache-2.0 | функции из GitHub |
| codeparrot/codeparrot-clean | 210M | **у каждого файла своя** (поле license, есть GPL) | только Python; перед публикацией весов оцените риск |
| open-web-math/open-web-math | 250M | ODC-By 1.0 + условия CommonCrawl | математика из веба |
| HuggingFaceTB/cosmopedia (stanford, openstax) | 60M + 40M | проверьте карточку | синтетические учебники, сгенерированы моделью |
| deepvk/cultura_ru_edu | 100M | Apache-2.0 | русские образовательные страницы |
| HuggingFaceTB/smol-smoltalk | 60M | Apache-2.0 | диалоги в ChatML |
| ZeroAgency/ru-big-russian-dataset (без math, roleplay) | 90M | MIT (карточка набора) | сборник из многих датасетов, часть ответов от других моделей |
| meta-math/MetaMathQA | 50M | MIT | ответы сгенерированы GPT-3.5: условия OpenAI |
| ZeroAgency/ru-big-russian-dataset (только math) | 50M | MIT | русская математика |

«Логические задачи» здесь — математические текстовые задачи: отдельного крупного открытого набора логических головоломок я не проверял.

Диалоги идут в формате ChatML. Отбрасываются строки с системным промптом, с цепочками рассуждений `<think>` и с упоминанием чужих моделей и компаний (Claude, GPT, OpenAI и подобные), чтобы Luna не училась называть себя ими. Тот же фильтр применён к SFT. Зацикленные тексты отбрасываются во всех источниках. Лицензии указаны по карточкам и не являются юридическим заключением.
