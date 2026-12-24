"""Стандартные бенчмарки через lm-evaluation-harness. Импорт не требует torch."""

# задача: (метрика, уровень случайного угадывания в %, примерно)
TASKS = {
    "arc_challenge": ("acc_norm", 25), "arc_easy": ("acc_norm", 25), "boolq": ("acc", 50),
    "hellaswag": ("acc_norm", 25), "openbookqa": ("acc_norm", 25), "piqa": ("acc_norm", 50),
    "winogrande": ("acc", 50),
}


def encode_pair(tok, context, continuation, max_len):
    """(входные токены, токены продолжения). Контекст при необходимости режется слева."""
    whole = tok.encode(context + continuation)
    split = min(len(tok.encode(context)), len(whole) - 1)
    cont = whole[split:][: max_len - 1]
    ids = ([tok.bos_id] + whole[:split] + cont)[-(max_len + 1):]
    return ids[:-1], cont


def parse_results(raw):
    rows = {}
    for task, (metric, chance) in TASKS.items():
        r = raw[task]
        err = r.get(f"{metric}_stderr,none")
        rows[task] = {"metric": metric, "value": 100 * float(r[f"{metric},none"]),
                      "stderr": 100 * float(err) if isinstance(err, (int, float)) else None,
                      "chance": chance}
    return rows


def markdown_table(report):
    if not report or "tasks" not in report:
        return f"## Бенчмарки\nНе измерены: {(report or {}).get('error', 'нет benchmarks.json')}"
    lines = ["## Бенчмарки", "", "| Задача | Метрика | Значение | Погрешность | Случайный уровень |",
             "|---|---|---|---|---|"]
    for task, r in report["tasks"].items():
        err = "—" if r["stderr"] is None else f"±{r['stderr']:.2f}%"
        lines.append(f"| {task} | {r['metric']} | {r['value']:.2f}% | {err} | ~{r['chance']}% |")
    if report.get("limit"):
        lines.append(f"\nПроверочный прогон: только {report['limit']} примеров на задачу.")
    return "\n".join(lines)


def run_benchmarks(model, tok, limit=None, batch_size=32):
    import lm_eval
    import torch
    from lm_eval.api.model import LM

    max_len = model.cfg["max_seq_len"]
    device = next(model.parameters()).device

    class LunaLM(LM):
        @torch.inference_mode()
        def loglikelihood(self, requests):
            pairs = [encode_pair(tok, *r.args, max_len) for r in requests]
            order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
            out = [None] * len(pairs)
            for start in range(0, len(order), batch_size):
                part = order[start:start + batch_size]
                width = max(len(pairs[i][0]) for i in part)
                x = torch.full((len(part), width), tok.eos_id, dtype=torch.long, device=device)
                for row, i in enumerate(part):  # right padding: causal модели маска не нужна
                    x[row, :len(pairs[i][0])] = torch.tensor(pairs[i][0], device=device)
                logp = torch.log_softmax(model(x).float(), -1)
                for row, i in enumerate(part):
                    ids, cont = pairs[i]
                    scores = logp[row, len(ids) - len(cont):len(ids)]
                    target = torch.tensor(cont, device=device)
                    out[i] = (float(scores.gather(1, target[:, None]).sum()),
                              bool((scores.argmax(-1) == target).all()))
            return out

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError

        def generate_until(self, requests):
            raise NotImplementedError

    results = lm_eval.simple_evaluate(model=LunaLM(), tasks=list(TASKS), limit=limit)
    return parse_results(results["results"])
