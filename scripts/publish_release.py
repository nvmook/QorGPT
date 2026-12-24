#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import getpass, os
from qorgpt.github import GitHub, PublishError, publish
from qorgpt.benchmarks import markdown_table
from qorgpt.utils import load_config, model_id, model_info, read_json, work_dir

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.environ.get("GITHUB_REPO"))
name, version = model_info()
mid = model_id()
ap.add_argument("--tag", default=f"{name.lower()}-v{version}")
ap.add_argument("--prerelease", action="store_true",
                default=os.environ.get("QORGPT_RELEASE_TYPE") == "prerelease")
ap.add_argument("--check-only", action="store_true", help="только проверить token и репозиторий")
ap.add_argument("--resume-published", action="store_true")
a = ap.parse_args()
token = os.environ.get("GITHUB_TOKEN") or getpass.getpass("GitHub token: ")
dist = work_dir() / "dist"
try:
    gh = GitHub(token, a.repo)
    if a.check_only:
        gh.check_access()
        print("token и репозиторий: OK")
        raise SystemExit(0)
    if load_config()["smoke"]:
        raise PublishError("smoke-модель не публикуется")
    report = read_json(dist / "gguf_report.json") or {}
    names = [f"{mid}.pt", f"{mid}.safetensors", "benchmarks.json", "tokenizer.model", "tokenizer_config.json",
             "config.json", "evaluation.json", "evaluation.txt", "gguf_report.json"]
    for kind in ("f16", "q8_0", "q4_k_m"):
        if report.get("files", {}).get(kind, {}).get("ok"):
            names.append(f"{mid}-{kind}.gguf")
        elif kind != "q4_k_m":
            raise PublishError(f"GGUF {kind} не прошёл проверку: публикация отменена")
    missing = [n for n in names if not (dist / n).exists()]
    if missing:
        raise PublishError(f"нет файлов: {missing}")
    ev = read_json(dist / "evaluation.json")
    body = (f"{name} {version}: {ev['parameters']:,} параметров, ChatML, RU/EN.\n\n"
            f"Pretraining val loss: {ev['pretraining']['val_loss']:.3f}; "
            f"SFT val loss: {ev['sft']['best_val_loss']:.3f}.\n\n"
            markdown_table(read_json(dist / "benchmarks.json")) + "\n\n"
            "Экспериментальная маленькая модель: возможны ошибки и выдумки (см. evaluation.txt).\n"
            "Лицензии и происхождение данных: docs/datasets.md. Права на коммерческое использование "
            "весов не проверены.\n\nSHA256 — в manifest.json. Части *.partNNN объединяются через cat.")
    print("Релиз:", publish(gh, [dist / n for n in names], dist, a.tag, f"QorGPT {name} {version}", body=body,
                            prerelease=a.prerelease,
                            resume_published=a.resume_published))
except PublishError as e:
    print(f"ПУБЛИКАЦИЯ НЕ УДАЛАСЬ: {e}\nВсе файлы сохранены в {dist}.\n"
          f"Вручную: GitHub → {a.repo} → Releases → Draft a new release → тег {a.tag} → "
          "приложите файлы из этой папки.", file=sys.stderr)
    raise SystemExit(1)
