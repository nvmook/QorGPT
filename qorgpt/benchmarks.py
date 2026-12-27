"""lm-evaluation-harness + MMLU-RU, HumanEval, MBPP. Импорт не требует torch."""
import math, traceback

from .codeeval import extract_code, run_program, truncate_completion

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
    report = report or {"error": "нет benchmarks.json"}
    tasks, errors = report.get("tasks") or {}, dict(report.get("errors") or {})
    if "error" in report:
        errors["все"] = report["error"]
    lines = ["## Бенчмарки"]
    if tasks:
        lines += ["", "| Задача | Метрика | Значение | Погрешность | Случайный уровень |", "|---|---|---|---|---|"]
        for task, r in tasks.items():
            err = "—" if r["stderr"] is None else f"±{r['stderr']:.2f}%"
            chance = "—" if r["chance"] is None else f"~{r['chance']}%"
            lines.append(f"| {task} | {r['metric']} | {r['value']:.2f}% | {err} | {chance} |")
        lines.append("\nMMLU-RU: 0-shot. HumanEval и MBPP: pass@1, greedy, своя реализация запуска; "
                     "сравнивать с чужими цифрами напрямую нельзя.")
    for name, message in errors.items():
        lines.append(f"\nНе измерены ({name}): {message}")
    if report.get("limit"):
        lines.append(f"\nПроверочный прогон: только {report['limit']} примеров на задачу.")
    return "\n".join(lines)


def accuracy_row(metric, hits, chance):
    p = sum(hits) / len(hits)
    return {"metric": metric, "value": 100 * p, "stderr": 100 * math.sqrt(p * (1 - p) / len(hits)),
            "chance": chance}


def score_pairs(model, tok, pairs, batch_size=32):
    """pairs: (входы, продолжение) -> [(logprob, совпало ли с greedy)]."""
    import torch
    device = next(model.parameters()).device
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    out = [None] * len(pairs)
    with torch.inference_mode():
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


def run_lm_eval(model, tok, limit):
    import lm_eval
    from lm_eval.api.model import LM

    class LunaLM(LM):
        def loglikelihood(self, requests):
            return score_pairs(model, tok, [encode_pair(tok, *r.args, model.cfg["max_seq_len"])
                                            for r in requests])

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError

        def generate_until(self, requests):
            raise NotImplementedError

    results = lm_eval.simple_evaluate(model=LunaLM(), tasks=list(TASKS), limit=limit)
    return parse_results(results["results"])


def _test_split(path, config=None, **kw):
    from datasets import load_dataset
    return load_dataset(path, config, split="test", **kw)


def mmlu_prompt(question, choices):
    options = "".join(f"{letter}. {c}\n" for letter, c in zip("ABCD", choices))
    return f"Вопрос: {question}\n{options}Ответ:"


def select_test_files(files, subjects=57):
    """test-файлы всех предметов; поддерживает обе раскладки parquet-ветки HF."""
    picked = sorted(f for f in files if f.endswith(".parquet") and
                    (f.endswith("-test.parquet") or "test" in f.split("/")[:-1]))
    found = {f.split("/")[0] for f in picked}
    if len(found) != subjects:  # частичный набор дал бы несравнимую цифру
        raise RuntimeError(f"MMLU-RU: предметов {len(found)} из {subjects}; файлы в репозитории: {sorted(files)[:8]}")
    return picked


def run_mmlu_ru(model, tok, limit):
    # репозиторий содержит скрипт, который datasets>=4 не запускает: берём его же parquet-версию
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download
    repo, rev = "NLPCoreTeam/mmlu_ru", "refs/convert/parquet"
    files = select_test_files(HfApi().list_repo_files(repo, repo_type="dataset", revision=rev))
    local = [hf_hub_download(repo, f, repo_type="dataset", revision=rev) for f in files]
    rows = load_dataset("parquet", data_files={"test": local}, split="test")
    if limit:
        rows = rows.select(range(0, len(rows), max(1, len(rows) // limit))[:limit])
    pairs, answers = [], []
    for r in rows:
        prompt = mmlu_prompt(r["question_ru"], r["choices_ru"])
        pairs += [encode_pair(tok, prompt, f" {x}", model.cfg["max_seq_len"]) for x in "ABCD"]
        answers.append(int(r["answer"]))
    scores = [s for s, _ in score_pairs(model, tok, pairs)]
    hits = [max(range(4), key=lambda j: scores[4 * i + j]) == a for i, a in enumerate(answers)]
    return accuracy_row("acc", hits, 25)


def _complete(model, tok, ids):
    from .generation import generate
    # Four space tokens are a normal Python indent. Do not cut the program there.
    new = generate(model, ids, max_new_tokens=384, eos_ids=(tok.eos_id, tok.im_end), temperature=0,
                   repetition_penalty=1.0)
    return tok.decode(new)


def run_humaneval(model, tok, limit):
    rows = _test_split("openai/openai_humaneval")
    hits = []
    for r in list(rows)[:limit]:
        body = truncate_completion(_complete(model, tok, [tok.bos_id] + tok.encode(r["prompt"])))
        hits.append(run_program(f"{r['prompt']}{body}\n{r['test']}\ncheck({r['entry_point']})"))
    return accuracy_row("pass@1", hits, None)


def run_mbpp(model, tok, limit):
    rows = _test_split("google-research-datasets/mbpp", "sanitized")
    hits = []
    for r in list(rows)[:limit]:
        ask = f"{r['prompt']}\nThe function must pass this test:\n{r['test_list'][0]}"
        code = extract_code(_complete(model, tok, tok.chat_prompt([{"role": "user", "content": ask}])))
        hits.append(run_program("\n".join([code, *r["test_imports"], *r["test_list"]])))
    return accuracy_row("pass@1", hits, None)


def run_benchmarks(model, tok, limit=None):
    """Возвращает (результаты, ошибки): сбой одного набора не теряет остальные."""
    code_limit = min(limit, 3) if limit else None
    tasks, errors = {}, {}
    for name, run in (("lm-eval", lambda: run_lm_eval(model, tok, limit)),
                      ("mmlu_ru", lambda: {"mmlu_ru": run_mmlu_ru(model, tok, limit)}),
                      ("humaneval", lambda: {"humaneval": run_humaneval(model, tok, code_limit)}),
                      ("mbpp", lambda: {"mbpp": run_mbpp(model, tok, code_limit)})):
        try:
            tasks.update(run())
            print(f"готово: {name}", flush=True)
        except Exception as e:
            traceback.print_exc()
            errors[name] = f"{type(e).__name__}: {e}"[:300]
    return tasks, errors
