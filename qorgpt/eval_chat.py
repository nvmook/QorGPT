"""Оценка разговорного качества и защиты от шаблонов (Distinct-N, Repetition Rate, Cyrillic Purity)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from qorgpt.infer import load_checkpoint, reply_once

EVAL_CONVERSATION_PROMPTS = [
    "Привет! Как проходит твой день?",
    "Кто ты и для чего тебя создали?",
    "Посоветуй, как расслабиться после долгого рабочего дня.",
    "Какая погода тебе больше нравится — солнечная или дождливая?",
    "Расскажи простыми словами, почему небо днём голубое.",
    "Мне сегодня грустно, поддержи меня парой тёплых слов.",
    "Что интересного можно почитать вечером?",
    "Любишь ли ты животных, например кошек или собак?",
    "Придумай короткую сказку в три предложения про маленький фонарик.",
    "Спасибо тебе за разговор! Пока!",
]


def distinct_n(texts: list[str], n: int = 2) -> float:
    all_ngrams: list[tuple[str, ...]] = []
    for t in texts:
        words = re.findall(r"[\wёЁ]+", t.lower())
        if len(words) >= n:
            all_ngrams.extend(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def cyrillic_share(texts: list[str]) -> float:
    joined = " ".join(texts).lower()
    letters = sum(ch.isalpha() for ch in joined)
    if not letters:
        return 0.0
    cyr = sum(("а" <= ch <= "я") or ch == "ё" for ch in joined)
    return cyr / letters


def evaluate_conversational_model(ckpt_dir: str | Path, out_json: str | Path = "") -> dict:
    tok, model, ck = load_checkpoint(ckpt_dir)
    dialogues: list[dict] = []
    answers: list[str] = []

    for q in EVAL_CONVERSATION_PROMPTS:
        ans = reply_once(tok, model, q, max_new=100, temp=0.65, min_p=0.08)
        dialogues.append({"prompt": q, "response": ans})
        answers.append(ans)

    non_empty = sum(1 for a in answers if len(a.strip()) >= 8)
    unique_openings = len({a[:28].lower() for a in answers if a.strip()})
    d2 = distinct_n(answers, 2)
    d3 = distinct_n(answers, 3)
    cyr = cyrillic_share(answers)

    report = {
        "codename": model.codename,
        "params": model.count_params(),
        "sft_val_loss": ck.get("sft_val_loss"),
        "non_empty_rate": round(non_empty / len(EVAL_CONVERSATION_PROMPTS), 4),
        "unique_openings_ratio": round(unique_openings / max(1, non_empty), 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "cyrillic_purity": round(cyr, 4),
        "dialogues": dialogues,
    }
    if out_json:
        Path(out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[eval] {model.codename} ({model.count_params():,} params) | "
        f"non_empty={report['non_empty_rate']:.0%} | unique_starts={report['unique_openings_ratio']:.0%} | "
        f"distinct-2={d2:.2f} | distinct-3={d3:.2f} | cyrillic={cyr:.0%}",
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    evaluate_conversational_model(args.ckpt, args.out)


if __name__ == "__main__":
    main()
