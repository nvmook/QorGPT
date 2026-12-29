# Обучение
- Шаг: 32 последовательности на все GPU. micro_batch 8; при OOM 4→2→1, accumulation растёт, расписание LR не меняется.
- AdamW + cosine с warmup, clip 1.0. GPU используют FP16 и GradScaler; Kaggle TPU v5e-8 использует BF16 через PyTorch/XLA, Colab TPU v5e-1 — BF16 через TorchTPU.
- SFT: loss только на ответах assistant и `<|im_end|>`; padding = -100; один диалог на последовательность.
- Gradient checkpointing: `grad_checkpointing: true` в yaml.

## Checkpoints
`last.pt` (+ `.prev.pt`, SHA256): модель, optimizer, scheduler, scaler, step, RNG, config. `best.pt` обновляется только при улучшении val loss. Для SFT `final.pt` = лучший.
Порядок данных зависит только от seed и номера шага, поэтому resume продолжает с того же batch.
Сохранение: каждые 20 минут, по SIGINT/SIGTERM и при достижении лимита сессии. При аварийной остановке Kaggle может не опубликовать Output всей сессии. В этом случае нужен последний доступный Output.

## Между сессиями Kaggle
`/kaggle/working` сохраняется через Save Version. В новой сессии: Add Input → Output прошлой версии, Run All. Не меняйте `SMOKE`, configs и версию tokenizer.

## Переход с GPU на TPU

В **Actions → Train QorGPT → Run workflow** выберите ту же модель, версию, тип релиза и режим. Дождитесь окончания старой цепочки запусков. Проверьте в Kaggle Output наличие `luna/checkpoints/pretraining/last.pt` и `last.pt.sha256`. Подойдёт и резервная пара `last.prev.pt` с контрольной суммой либо завершённый `final.pt`. Для продолжения нужен весь Output вместе с токенизатором и данными.

| Последний сохранённый Output | command | accelerator | previous | session |
| --- | --- | --- | --- | --- |
| GPU, сессия 1, `-a` | start | tpu | gpu | 2 |
| GPU, сессия 2, `-b` | start | tpu | gpu | 3 |
| TPU, сессия 3, `-tpu-a` | start | tpu | tpu | 4 |
| TPU, сессия 3, `-tpu-a`, возврат на GPU | start | gpu | tpu | 4 |

Оставьте `token` пустым. Сессия 1 начинает новое обучение. При ручном продолжении укажите номер **следующей** сессии. Для автоматических продолжений workflow сам обновляет `previous`. Уже запущенная GPU-сессия сама на TPU не переходит.

Экспериментальный режим запрашивает TPU v5e-8 и использует PyTorch/XLA 2.9.0. Для полного обучения 8 реплик обрабатывают по 2 последовательности за 2 прохода. Глобальный batch остаётся равным 32. Восстанавливаются веса, моменты AdamW, scheduler и номер шага. При возврате с BF16 на FP16 GradScaler инициализируется заново. Из-за разной точности значения loss могут отличаться.

Бюджет на подготовку и обучение составляет 7,5 часа от старта скрипта. После обучения экспорт и бенчмарки работают на CPU. Если к 8 часам 15 минутам полные бенчмарки не закончились, отчёт отметит тайм-аут. После публикации их можно повторить через `command=benchmark` на GPU.

## Проблемы
- DDP не стартовал: запуск повторится на одной GPU с предупреждением.
- Участие обеих GPU: строка `DDP: rank0 ...; rank1 ...` после первого шага.
- Датасет недоступен: ошибка с именем источника; замена не делается сама.

## Диалоги и смена темы

При подготовке SFT берём русские диалоги [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) и сохраняем одну связную ветку на обсуждение. У слишком длинных бесед удаляем с конца целые пары реплик. В `summary.json` поле `multi_turn` показывает, сколько диалогов сохранили хотя бы две пары реплик.

В `configs/sft.yaml` доля `salutation_prob` задаёт вероятность добавить к подходящему русскому запросу короткое приветствие из обучающей части OpenAssistant. Значение по умолчанию равно 0,1. Ответ остаётся исходным. Чтобы отключить эту вариацию, укажите 0. Повтор локальных примеров по умолчанию отключён. До балансировки языков оставляем до двух вариантов с одинаковым длинным ответом. Для локальных данных ограничение касается и коротких ответов.

Существующие данные и чекпоинты SFT сохраняются при возобновлении. Чтобы повторить только SFT, создайте новый каталог `QORGPT_WORK`, скопируйте в него `tokenizer/` и `checkpoints/pretraining/` из одного завершённого предобучения вместе с файлами контрольных сумм. Используйте ту же конфигурацию модели. Затем запустите в одном окружении следующие команды.

```bash
python scripts/prepare_data.py --stage sft
python scripts/sft.py
python scripts/evaluate.py
python scripts/export_pt.py
python scripts/export_gguf.py
```

В `dist/evaluation.json` остаются исходные ответы и история. Сравнивайте версии на одинаковых настройках генерации.

- `instruction` и `fruit_reworded_*` проверяют разные формулировки одной задачи. Словарь фруктов ограничен.
- `topic_switch` получает фактический ответ модели. `recall_a` и `recall_b` различаются порядком слов в истории.
- В `calculator_ru_*` поле `has_four_arithmetic_ops` отмечает наличие четырёх арифметических операций в синтаксическом дереве Python. Проверка не запускает код и не гарантирует правильность вычислений.
- `predict_output_*` сравнивают ответ с ожидаемым выводом программы.

Новые контрольные запросы исключаются из подготовки диалогов по нормализованному тексту. Для перечисления фруктов исключаются и похожие запросы с указанием запятой. Свободные веб-тексты и прежние веса могут содержать близкие примеры. Старые задания, например `calculator` на английском, есть в локальных данных и служат только для диагностики.

На телефоне откройте заново экспортированный GGUF со встроенным шаблоном ChatML в новом чате. Изменения в Python не обновляют уже скачанный файл.

## Выбор Kaggle / Colab и TPU

В **Actions → Train QorGPT → Run workflow** доступны отдельные поля для текущего и предыдущего запуска:

| Поле | Что выбрать |
| --- | --- |
| `platform` | Где запускать текущую сессию: `kaggle` или `colab` |
| `accelerator` | `gpu` или `tpu`; Colab в этом workflow использует TPU |
| `tpu_model` | `v5e-8` для Kaggle TPU либо `v5e-1` для Colab |
| `previous_platform` | Где находится Output предыдущей сессии: `kaggle` или `colab` |
| `previous` | Тип ускорителя предыдущей Kaggle-сессии (`gpu` / `tpu`); для Colab-источника игнорируется |
| `session` | Номер **новой** сессии. Например, `3` означает, что предыдущая — `2` |
| `previous_run_id` | GitHub Actions Run ID предыдущей Colab-сессии; обязателен, когда `session > 1` и `previous_platform=colab` |

Допустимые сочетания:

- Kaggle + GPU — обычный Kaggle GPU runtime.
- Kaggle + TPU + `v5e-8` — существующий PyTorch/XLA launcher на восемь TPU-реплик.
- Colab + TPU + `v5e-1` — отдельный однокристальный TorchTPU launcher.
- `v5e-8` на Colab и `v5e-1` на Kaggle отклоняются до запуска.

### Возобновление между платформами

Colab workflow шифрует архив `QORGPT_WORK` (AES-256-GCM) до загрузки GitHub Actions Artifact `qorgpt-resume` (срок хранения — 90 дней). Это важно для публичных репозиториев: доступ к самому artifact всё равно определяется правами GitHub, поэтому в artifact хранится только зашифрованный файл. Он содержит tokenizer, подготовленные shard-файлы и checkpoint optimizer/scheduler.

- Kaggle → Kaggle: Kaggle подключает предыдущий kernel Output как `kernel_sources`.
- Kaggle → Colab: Colab runner скачивает Output предыдущего Kaggle kernel через `KAGGLE_JSON`, затем загружает архив в Colab runtime.
- Colab → Colab: укажите `previous_run_id`; Actions скачает artifact предыдущего workflow run.
- Colab → Kaggle: укажите `previous_run_id`; Actions скачает artifact и создаст приватный Kaggle Dataset с архивом, который подключается к новому kernel.

Для Colab добавьте в **GitHub → Settings → Secrets and variables → Actions** секреты `COLAB_ADC_JSON` и `RESUME_ENCRYPTION_KEY`. Первый — содержимое Google Application Default Credentials JSON, созданного с нужными Colab scopes. Второй — постоянный случайный ключ для шифрования checkpoint artifact. Создайте его один раз, например `python -c "import secrets; print(secrets.token_urlsafe(32))"`, и сохраните только в GitHub Secret. Не меняйте ключ между сессиями, иначе старый artifact нельзя будет расшифровать.

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

Скопируйте содержимое `~/.config/gcloud/application_default_credentials.json` в secret `COLAB_ADC_JSON`. Не добавляйте этот JSON в репозиторий. Для перехода Kaggle → Colab также должен быть задан существующий secret `KAGGLE_JSON`; для скачивания датасетов может использоваться `HF_TOKEN`.

Пример: продолжить обучение после Kaggle GPU session 2 на Colab TPU:

| Поле | Значение |
| --- | --- |
| `platform` | `colab` |
| `accelerator` | `tpu` |
| `tpu_model` | `v5e-1` |
| `previous_platform` | `kaggle` |
| `previous` | `gpu` |
| `session` | `3` |
| `previous_run_id` | оставить пустым |
| `command` | `start` |

Colab запускает ограниченную сессию, возвращает `qorgpt-resume` artifact, а если обучение не завершено — workflow автоматически создаёт следующую сессию и передаёт Run ID предыдущей.

Важно: Google Colab CLI может запросить runtime только при наличии соответствующего доступа/квоты на аккаунте. Наличие выбора `v5e-1` в workflow не гарантирует, что Google выделит TPU. Реальный TPU-запуск и совместимость установленной версии TorchTPU должны быть проверены на аккаунте пользователя; локальные CI-тесты не эмулируют TPU. Архив передаётся в Actions после штатного завершения удалённой сессии. Если Colab runtime будет аварийно уничтожен до возврата архива, текущая сессия не сможет передать свой последний локальный checkpoint; продолжение останется доступно из последнего успешно сохранённого источника.
