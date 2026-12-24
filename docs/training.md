# Обучение
- Шаг: 32 последовательности на все GPU. micro_batch 8; при OOM 4→2→1, accumulation растёт, расписание LR не меняется.
- AdamW + cosine с warmup, FP16 + GradScaler, clip 1.0. BF16 не используется.
- SFT: loss только на ответах assistant и `<|im_end|>`; padding = -100; один диалог на последовательность.
- Gradient checkpointing: `grad_checkpointing: true` в yaml.

## Checkpoints
`last.pt` (+ `.prev.pt`, SHA256): модель, optimizer, scheduler, scaler, step, RNG, config. `best.pt` обновляется только при улучшении val loss. Для SFT `final.pt` = лучший.
Порядок данных зависит только от seed и номера шага, поэтому resume продолжает с того же batch.
Сохранение: каждые 20 минут, по SIGINT/SIGTERM и при достижении лимита сессии. При жёстком уничтожении процесса теряется до 20 минут.

## Между сессиями Kaggle
`/kaggle/working` сохраняется через Save Version. В новой сессии: Add Input → Output прошлой версии, Run All. Не меняйте `SMOKE`, configs и версию tokenizer.

## Проблемы
- DDP не стартовал: запуск повторится на одной GPU с предупреждением.
- Участие обеих GPU: строка `DDP: rank0 ...; rank1 ...` после первого шага.
- Датасет недоступен: ошибка с именем источника; замена не делается сама.
