"""Метрики и тестовые генерации. Качество не оценивается автоматически «на глаз»."""
import re

import torch

from . import checkpoint as ckpt
from .generation import find_loop, generate
from .model import Luna
from .probes import CALCULATORS, FRUIT_REQUESTS, OUTPUT_CASES, RECALL, calculator_structure
from .tokenizer import Tokenizer
from .utils import read_json, work_dir, write_json

PROMPTS = [
    ("russian", "Что такое фотосинтез? Ответь кратко."),
    ("english", "What is the capital of Japan?"),
    ("instruction", FRUIT_REQUESTS[0]),
    ("math", "Сколько будет 17 + 25?"),
    ("code", "Write a Python function that returns the square of a number."),
    ("recipe_ru", "Дай рецепт винегрета."),
    ("recipe_en", "How do I make bread?"),
    ("explain_input", "what is input on python"),
    ("calculator", "write calculator on python"),
    ("lowllm", "what is LowLLM"),
    ("lowllm_ru", "кто разработчик Low-LLM?"),
    ("hello_ru", "привет"),
    ("what_python_ru", "что такое python"),
]
NO_CODE = ("recipe_ru", "recipe_en")
CODE_MARKS = ("```", "def ", "import ", "print(")
CHECKS = {"english": "tokyo", "math": "42", "lowllm": "kondr", "lowllm_ru": "kondr"}  # только то, что можно проверить строкой
EXPLAIN_FIRST = ("explain_input", "what_python_ru")  # сначала слова, потом код в ```


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = ckpt.load(path)
    if data is None:
        raise FileNotFoundError(path)
    model = Luna(data["config"]["model"]).to(device)
    model.load_state_dict(data["model"])
    return model.eval(), data["config"]


# Conservative probes, not a general semantic grader. Keep raw completions in the report.
FRUITS = (
    "яблоко яблоки", "груша груши", "банан бананы", "апельсин апельсины",
    "слива сливы", "персик персики", "манго", "абрикос абрикосы", "киви",
    "лимон лимоны", "мандарин мандарины", "ананас ананасы", "виноград",
    "гранат гранаты", "нектарин нектарины", "грейпфрут грейпфруты", "хурма",
)
FRUIT_IDS = {word: i for i, forms in enumerate(FRUITS) for word in forms.split()}


def three_fruits(text):
    parts = text.strip().lower().removesuffix(".").split(",")
    ids = {FRUIT_IDS.get(p.strip()) for p in parts}
    return len(parts) == len(ids) == 3 and None not in ids and "\n" not in text.strip()


def chat_probe(model, tok, kind, question, history=()):
    messages = [*history, {"role": "user", "content": question}]
    ids = tok.chat_prompt(messages)
    budget = 384 if kind.startswith("calculator") else 128
    new = generate(model, ids, max_new_tokens=budget, eos_ids=(tok.eos_id, tok.im_end),
                   temperature=0)
    row = {"kind": kind, "prompt": question, "answer": tok.decode(new).strip(),
           "looped": bool(find_loop(new))}
    if history:
        row["history"] = history
    return row


def follow_up_probes(model, tok, first):
    # Feed the actual generated answer back, even when it was wrong.
    history = [{"role": "user", "content": first["prompt"]},
               {"role": "assistant", "content": first["answer"]}]
    chat = chat_probe(model, tok, "topic_switch", "как дела", history)
    words = set(re.findall(r"[а-яё]+", chat["answer"].lower()))
    greetings = {"хорошо", "отлично", "нормально", "неплохо", "порядке", "прекрасно"}
    chat["auto_check_passed"] = bool(words & greetings) and words.isdisjoint(FRUIT_IDS)
    yield chat

    # A model ignoring the history entirely must not pass the follow-up check.
    for name, items in (("a", "туман, берег, ручей"), ("b", "ручей, берег, туман")):
        context = [{"role": "user", "content": "Назови три слова через запятую."},
                   {"role": "assistant", "content": items}]
        row = chat_probe(model, tok, "recall_" + name, RECALL, context)
        row["auto_check_passed"] = row["answer"].lower().rstrip(".") == items.split(",")[0]
        yield row


def transfer_probes(model, tok):
    for i, question in enumerate(FRUIT_REQUESTS[1:], 1):
        row = chat_probe(model, tok, f"fruit_reworded_{i}", question)
        row["auto_check_passed"] = three_fruits(row["answer"])
        yield row
    for i, question in enumerate(CALCULATORS, 1):
        row = chat_probe(model, tok, f"calculator_ru_{i}", question)
        row["has_four_arithmetic_ops"] = calculator_structure(row["answer"])
        yield row
    for i, (question, expected) in enumerate(OUTPUT_CASES, 1):
        row = chat_probe(model, tok, f"predict_output_{i}", question)
        row["expected_output"] = expected
        row["auto_check_passed"] = row["answer"] == expected
        yield row


def evaluate(out_dir=None):
    w = work_dir()
    out_dir = out_dir or w / "dist"
    tok = Tokenizer(w / "tokenizer" / "tokenizer.model")
    model, _ = load_model(w / "checkpoints" / "sft" / "final.pt")
    results = []
    for kind, q in PROMPTS:
        r = chat_probe(model, tok, kind, q)
        answer = r["answer"]
        if kind in CHECKS:
            r["auto_check_passed"] = CHECKS[kind] in answer.lower()
        if kind == "instruction":
            r["auto_check_passed"] = three_fruits(answer)
        if kind in EXPLAIN_FIRST:
            r["explains_before_code"] = bool(answer) and not answer.lstrip().startswith("```")
        if kind in NO_CODE:
            r["no_unwanted_code"] = not any(m in answer for m in CODE_MARKS)
        results.append(r)
        if kind == "instruction":
            results.extend(follow_up_probes(model, tok, r))
    results.extend(transfer_probes(model, tok))
    report = {
        "parameters": model.num_parameters(),
        "data": {"pretraining": read_json(w / "data" / "pretrain" / "summary.json"),
                 "sft": read_json(w / "data" / "sft" / "summary.json")},
        "pretraining": read_json(w / "checkpoints" / "pretraining" / "metrics.json"),
        "sft": read_json(w / "checkpoints" / "sft" / "metrics.json"),
        "generations": results,
        "note": "Генерации приведены как есть (greedy). Они не доказывают общих способностей модели.",
    }
    write_json(out_dir / "evaluation.json", report)
    lines = [f"Параметры: {report['parameters']:,}"]
    for s in ("pretraining", "sft"):
        lines.append(f"{s}: {report[s]}")
    for r in results:
        for m in r.get("history", []):
            lines.append(f"{m['role']}> {m['content']}")
        lines.append(f"\n[{r['kind']}] {r['prompt']}\n{r['answer']}")
        if "auto_check_passed" in r:
            lines.append(f"auto_check_passed: {r['auto_check_passed']}")
        for key in ("explains_before_code", "looped", "has_four_arithmetic_ops", "expected_output"):
            if key in r:
                lines.append(f"{key}: {r[key]}")
        if "no_unwanted_code" in r:
            lines.append(f"no_unwanted_code: {r['no_unwanted_code']}")
    (out_dir / "evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
