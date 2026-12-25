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
