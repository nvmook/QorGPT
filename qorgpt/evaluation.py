"""Метрики и тестовые генерации. Качество не оценивается автоматически «на глаз»."""
import torch

from . import checkpoint as ckpt
from .generation import find_loop, generate
from .model import Luna
from .tokenizer import Tokenizer
from .utils import read_json, work_dir, write_json

PROMPTS = [
    ("russian", "Что такое фотосинтез? Ответь кратко."),
    ("english", "What is the capital of Japan?"),
    ("instruction", "Перечисли три фрукта через запятую."),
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


def evaluate(out_dir=None):
    w = work_dir()
    out_dir = out_dir or w / "dist"
    tok = Tokenizer(w / "tokenizer" / "tokenizer.model")
    model, _ = load_model(w / "checkpoints" / "sft" / "final.pt")
    results = []
    for kind, q in PROMPTS:
        ids = tok.chat_prompt([{"role": "user", "content": q}])
        new = generate(model, ids, max_new_tokens=128, eos_ids=(tok.eos_id, tok.im_end), temperature=0)
        answer = tok.decode(new).strip()
        r = {"kind": kind, "prompt": q, "answer": answer}
        if kind in CHECKS:
            r["auto_check_passed"] = CHECKS[kind] in answer.lower()
        r["looped"] = bool(find_loop(new))
        if kind in EXPLAIN_FIRST:
            r["explains_before_code"] = bool(answer) and not answer.lstrip().startswith("```")
        if kind in NO_CODE:
            r["no_unwanted_code"] = not any(m in answer for m in CODE_MARKS)
        results.append(r)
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
        lines.append(f"\n[{r['kind']}] {r['prompt']}\n{r['answer']}")
        if "auto_check_passed" in r:
            lines.append(f"auto_check_passed: {r['auto_check_passed']}")
        for key in ("explains_before_code", "looped"):
            if key in r:
                lines.append(f"{key}: {r[key]}")
        if "no_unwanted_code" in r:
            lines.append(f"no_unwanted_code: {r['no_unwanted_code']}")
    (out_dir / "evaluation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
