"""Анти-шаблонный потоковый пайплайн данных QorGPT (оптимизирован для 1-Luna 1.0M + поддержка HF_TOKEN).

Почему микро-модели на 1 млн параметров обычно либо несут бред, либо зубрят 5 шаблонов:
1. Если кормить 1M-модель сырым веб-мусором, таблицами и канцеляритом, её 128-мерное состояние
   размазывается и выдаёт «словесный салат».
2. Если кормить её синтетическими шаблонами, она вызубривает их как `if-else`.

Решение для `1-Luna`:
- **Readability-фильтр русского языка**: в Pretrain попадают только живые, понятные абзацы и диалоги
  с естественной длиной слов и высокой долей чистой кириллицы, сразу в `uint16` `tokens.bin`
  (соотношение ~100 токенов на 1 параметр = 100M+ уникальных токенов, переобучение физически невозможно).
- **Двойная дедупликация SFT (и по вопросу, и по началу ответа!)**: ни один шаблонный зачин ответа
  не может повториться в датасете сотни раз.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np

from qorgpt.tokenizer import QorBPE

ARCHAIC = set("ѣіѳѵѢІѲѴ")

BAD_PHRASES = (
    "как языковая модель",
    "как ии-модель",
    "как искусственный интеллект",
    "openai",
    "chatgpt",
    "http://",
    "https://",
    "www.",
    "<html",
    "&quot;",
)

# Небольшой набор разнообразных (неповторяющихся по формулировке!) диалогов самоидентификации 1-Luna.
# Добавляется максимум 1-2 раза на весь 65-тысячный датасет, чтобы модель знала своё имя, но не сваливалась в шаблон.
LUNA_IDENTITY_DIALOGUES: list[list[tuple[str, str]]] = [
    [
        ("Привет! Ты кто?", "Привет! Я 1 Luna — маленькая русскоязычная модель на миллион параметров из проекта QorGPT. О чём поболтаем?"),
        ("А почему тебя назвали Луна?", "Luna — имя первой экспериментальной модели линейки QorGPT: компактной, лёгкой и созданной с нуля."),
    ],
    [
        ("Как тебя зовут?", "Меня зовут 1 Luna, я первая компактная нейросеть проекта QorGPT. А тебя как зовут?"),
    ],
    [
        ("Что ты умеешь делать?", "Я учусь поддерживать живой разговор на русском языке, отвечать на повседневные вопросы и просто составлять компанию в беседе."),
    ],
    [
        ("Привет, как у тебя дела?", "Привет! Всё отлично, настроение бодрое. Как проходит твой день?"),
    ],
    [
        ("Здравствуй!", "Здравствуй! Рада пообщаться. Расскажи, что нового или что сегодня интересно обсудить?"),
    ],
    [
        ("Доброе утро!", "Доброе утро! Пусть день сложится легко и удачно. Уже выпил чай или кофе?"),
    ],
    [
        ("Добрый вечер", "Добрый вечер! Как прошёл день, удалось немного передохнуть?"),
    ],
    [
        ("Мне немного скучно.", "Давай разгоним скуку! Можем обсудить любимые фильмы, книги, необычные факты о природе или придумать короткую историю."),
    ],
    [
        ("Спасибо за беседу!", "Всегда пожалуйста! Было очень приятно поговорить, заходи ещё."),
    ],
    [
        ("Пока!", "Пока! Хорошего тебе настроения и до скорой встречи."),
    ],
]

_PAREN_NOISE_RE = re.compile(r"\([^()]{1,90}\)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def get_hf_token() -> str | None:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return tok or None


class BloomDedup:
    """64-битный двуххэшевый фильтр Блума на blake2b для потоковой дедупликации без затрат RAM."""

    def __init__(self, bits: int = 1 << 27):
        self.mask = bits - 1
        self.data = bytearray(bits >> 3)

    def seen(self, text: str) -> bool:
        digest = hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "little") & self.mask
        h2 = int.from_bytes(digest[8:], "little") & self.mask
        i1, b1 = h1 >> 3, 1 << (h1 & 7)
        i2, b2 = h2 >> 3, 1 << (h2 & 7)
        already = bool((self.data[i1] & b1) and (self.data[i2] & b2))
        self.data[i1] |= b1
        self.data[i2] |= b2
        return already


def clean_readable_russian(text: str, min_len: int = 110, max_len: int = 1500) -> str | None:
    """Отбирает только чистый, естественный и легко читаемый русский текст (без канцелярита и мусора)."""
    if not text or len(text) < min_len:
        return None
    if len(text) > max_len:
        cut = text.rfind(". ", min_len, max_len)
        if cut < min_len:
            cut = text.rfind("\n", min_len, max_len)
        if cut < min_len:
            return None
        text = text[: cut + 1]

    if any(ch in ARCHAIC for ch in text):
        return None
    low = text.lower()
    if any(bad in low for bad in BAD_PHRASES):
        return None

    n = len(text)
    digits = sum(ch.isdigit() for ch in text)
    if digits > n * 0.05:
        return None

    letters = sum(ch.isalpha() for ch in low)
    if letters < 50:
        return None
    cyr = sum(("а" <= ch <= "я") or ch == "ё" for ch in low)
    if (cyr / letters) < 0.82:
        return None

    words = text.split()
    if len(words) < 14:
        return None
    avg_w = letters / len(words)
    # Отсекаем тяжёлый бюрократический/наукообразный канцелярит и битые склейки слов
    if not (3.4 <= avg_w <= 7.4):
        return None

    text = re.sub(r"\n{3,}", "\n\n", _MULTI_SPACE_RE.sub(" ", text)).strip()
    if text[-1] not in ".!?…»\"":
        return None
    return text if len(text) >= min_len else None


_SPECIAL_MARK_RE = re.compile(r"<\|?(?:unk|pad|bos|eos|user|assistant)\|?>", re.IGNORECASE)


def sanitize_dialogue_text(s: str) -> str:
    """Убирает служебные токены из пользовательского текста, чтобы не ломать формат диалога."""
    return _SPECIAL_MARK_RE.sub(" ", s or "")


def clean_chat_turn(s: str) -> str:
    s = sanitize_dialogue_text(s)
    s = re.sub(r"[ \t]+", " ", (s or "").replace("\r\n", "\n")).strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    if s.startswith(("- ", "— ", "• ")):
        s = s[2:].strip()
    if s and s[0].islower() and ("а" <= s[0] <= "я" or s[0] == "ё"):
        s = s[0].upper() + s[1:]
    return s


def is_good_chat_pair(q: str, a: str, max_q: int = 220, max_a: int = 340, max_a_words: int = 48) -> bool:
    if not (3 <= len(q) <= max_q and 14 <= len(a) <= max_a):
        return False
    low = (q + " " + a).lower()
    if any(b in low for b in BAD_PHRASES):
        return False
    if "```" in low:
        return False

    letters = sum(ch.isalpha() for ch in low)
    if letters < 12:
        return False
    cyr = sum(("а" <= ch <= "я") or ch == "ё" for ch in low)
    if (cyr / letters) < 0.84:
        return False

    a_words = a.split()
    if not (3 <= len(a_words) <= max_a_words):
        return False
    return True


# ---------------------------------------------------- потоки HuggingFace

def _iter_fineweb_ru(token: str | None):
    from datasets import load_dataset

    for repo, cfg in (
        ("krysyuk/fineweb-2-russian-quality-full", "default"),
        ("HuggingFaceFW/fineweb-2", "rus_Cyrl"),
    ):
        try:
            print(f"[data] стриминг русского текста {repo} ({cfg}) ...", flush=True)
            ds = load_dataset(repo, cfg, split="train", streaming=True, token=token)
            for row in ds:
                raw = str(row.get("text") or "")
                for para in raw.split("\n\n"):
                    clean = clean_readable_russian(para, min_len=120, max_len=1400)
                    if clean:
                        yield clean
        except Exception as exc:
            print(f"[data] {repo} пропущен ({type(exc).__name__}: {exc})", flush=True)


def _iter_simple_wiki_ru(token: str | None):
    from datasets import load_dataset

    try:
        print("[data] стриминг вводных абзацев wikimedia/wikipedia (20231101.ru) ...", flush=True)
        ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True, token=token)
        for row in ds:
            raw = str(row.get("text") or "").strip()
            if not raw:
                continue
            # Берём только первый понятный вводный абзац статьи и очищаем скобочные транскрипции/даты
            lead = raw.split("\n\n", 1)[0].strip()
            lead = _PAREN_NOISE_RE.sub("", lead)
            lead = re.sub(r"\s{2,}", " ", lead).strip()
            clean = clean_readable_russian(lead, min_len=110, max_len=950)
            if clean:
                yield clean
    except Exception as exc:
        print(f"[data] Wikipedia RU пропущена ({type(exc).__name__}: {exc})", flush=True)


def _iter_pretrain_dialogues(token: str | None):
    """Живой диалоговый поток в формате <user>...<assistant>...<eos> для мягкого знакомства базы со структурой чата."""
    from datasets import load_dataset

    try:
        ds = load_dataset("Den4ikAI/russian_dialogues", split="train", streaming=True, token=token)
        for row in ds:
            if row.get("relevance") != 1:
                continue
            q = clean_chat_turn(str(row.get("question") or ""))
            a = clean_chat_turn(str(row.get("answer") or ""))
            if is_good_chat_pair(q, a, max_q=180, max_a=260):
                yield f"<user>{q}\n<assistant>{a}<eos>"
    except Exception as exc:
        print(f"[data] russian_dialogues (pretrain) пропущен ({type(exc).__name__}: {exc})", flush=True)


def build_sft_conversations(
    out_jsonl: str | Path,
    target_conversations: int = 65000,
    seed: int = 42,
    local_dialogues: list[list[tuple[str, str]]] | None = None,
) -> int:
    """Собирает строго дедуплицированный (по вопросу И по ответу!) разговорный SFT-корпус без шаблонов."""
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    token = get_hf_token()

    conversations: list[list[tuple[str, str]]] = []
    seen_q: set[str] = set()
    seen_a: set[str] = set()

    def try_add(turns: list[tuple[str, str]], allow_dup_a: bool = False) -> bool:
        if not turns:
            return False
        q0, a0 = turns[0]
        qk = re.sub(r"\W+", "", q0[:55].lower())
        ak = re.sub(r"\W+", "", a0[:55].lower())
        if len(qk) < 2 or qk in seen_q:
            return False
        if not allow_dup_a and (len(ak) < 6 or ak in seen_a):
            return False
        seen_q.add(qk)
        if not allow_dup_a:
            seen_a.add(ak)
        conversations.append(turns)
        return True

    # Якоря самоидентификации 1-Luna — максимум 1 копия каждого (никакого вызубривания!)
    for conv in LUNA_IDENTITY_DIALOGUES:
        conversations.append(list(conv))

    if local_dialogues is not None:
        for conv in local_dialogues:
            try_add(conv, allow_dup_a=True)
    else:
        from datasets import load_dataset

        # 1. Естественные короткие живые диалоги Den4ikAI/russian_dialogues (~60%)
        q_dial = int(target_conversations * 0.60)
        try:
            print(f"[sft] качаю живые диалоги Den4ikAI/russian_dialogues (до {q_dial:,}) ...", flush=True)
            ds = load_dataset("Den4ikAI/russian_dialogues", split="train", streaming=True, token=token)
            got = scanned = 0
            for row in ds:
                scanned += 1
                if scanned > q_dial * 25 or got >= q_dial:
                    break
                if row.get("relevance") != 1:
                    continue
                q = clean_chat_turn(str(row.get("question") or ""))
                a = clean_chat_turn(str(row.get("answer") or ""))
                if is_good_chat_pair(q, a, max_q=170, max_a=185, max_a_words=32) and try_add([(q, a)]):
                    got += 1
            print(f"[sft] добавлено бытовых диалогов: {got:,}", flush=True)
        except Exception as exc:
            print(f"[sft] Den4ikAI/russian_dialogues недоступен ({type(exc).__name__}: {exc})", flush=True)

        # 2. Короткие понятные объяснения и советы (~15%; длинные «простыни» отсекаем для 1M-модели)
        q_alp = int(target_conversations * 0.15)
        got_alp = 0
        for repo in ("d0rj/alpaca-cleaned-ru", "IlyaGusev/ru_turbo_alpaca"):
            if got_alp >= q_alp:
                break
            try:
                print(f"[sft] качаю короткие объяснения из {repo} ...", flush=True)
                ds = load_dataset(repo, split="train", streaming=True, token=token)
                for row in ds:
                    if got_alp >= q_alp:
                        break
                    inst = str(row.get("instruction") or row.get("prompt") or "").strip()
                    inp = str(row.get("input") or "").strip()
                    if inp and len(inp) > 90:
                        continue
                    q = clean_chat_turn(f"{inst} {inp}".strip() if inp else inst)
                    a = clean_chat_turn(str(row.get("output") or row.get("response") or ""))
                    if is_good_chat_pair(q, a, max_q=170, max_a=180, max_a_words=32) and try_add([(q, a)]):
                        got_alp += 1
                print(f"[sft] собрано объяснений: {got_alp:,}", flush=True)
            except Exception as exc:
                print(f"[sft] {repo} недоступен ({type(exc).__name__}: {exc})", flush=True)

        # 3. Двухходовые связные беседы из GrandMaster-PRO-MAX (оставшийся бюджет)
        rem = max(0, target_conversations - len(conversations))
        if rem > 0:
            try:
                print(f"[sft] качаю multi-turn диалоги Vikhrmodels/GrandMaster-PRO-MAX (до {rem:,}) ...", flush=True)
                ds = load_dataset("Vikhrmodels/GrandMaster-PRO-MAX", split="train", streaming=True, token=token)
                got_gm = scanned = 0
                for row in ds:
                    scanned += 1
                    if scanned > rem * 10 or got_gm >= rem:
                        break
                    if row.get("prompt_lang") not in (None, "ru") or row.get("answer_lang") not in (None, "ru"):
                        continue
                    conv_raw = row.get("conversation") or []
                    if not isinstance(conv_raw, list) or len(conv_raw) < 2:
                        continue
                    turns: list[tuple[str, str]] = []
                    i = 0
                    while i + 1 < len(conv_raw) and len(turns) < 2:
                        u = clean_chat_turn(str((conv_raw[i] or {}).get("content") or ""))
                        a = clean_chat_turn(str((conv_raw[i + 1] or {}).get("content") or ""))
                        i += 2
                        if is_good_chat_pair(u, a, max_q=180, max_a=190, max_a_words=34):
                            turns.append((u, a))
                        else:
                            break
                    if turns and try_add(turns):
                        got_gm += 1
                print(f"[sft] добавлено multi-turn бесед: {got_gm:,}", flush=True)
            except Exception as exc:
                print(f"[sft] GrandMaster-PRO-MAX недоступен ({type(exc).__name__}: {exc})", flush=True)

    rng.shuffle(conversations)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for turns in conversations:
            f.write(json.dumps({"turns": turns}, ensure_ascii=False) + "\n")

    print(f"[sft] сохранено {len(conversations):,} уникальных бесед -> {out_jsonl}", flush=True)
    return len(conversations)


def build_pretrain_dataset(
    out_dir: str | Path,
    target_tokens: int = 100_000_000,
    vocab_size: int = 2048,
    sft_conversations: int = 65000,
    seed: int = 42,
    local_texts: list[str] | None = None,
    local_dialogues: list[list[tuple[str, str]]] | None = None,
) -> dict:
    """Потоково собирает `bpe.json`, `tokens.bin` (uint16) и `sft.jsonl` без лишних файлов на диске."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    token = get_hf_token()
    t0 = time.time()

    if token:
        print("[auth] HF_TOKEN активен — используется авторизованный доступ к HuggingFace Hub.", flush=True)
    else:
        print("[auth] HF_TOKEN не задан — скачивание публичных датасетов в анонимном режиме.", flush=True)

    bpe_path = out_dir / "bpe.json"
    bin_path = out_dir / "tokens.bin"
    meta_path = out_dir / "tokens_meta.json"
    sft_path = out_dir / "sft.jsonl"

    # 1. Обучение компактного lossless словаря QorBPE
    if bpe_path.is_file():
        tok = QorBPE.load(bpe_path)
        print(f"[bpe] загружен словарь: {len(tok.vocab)} токенов", flush=True)
    else:
        print(f"[bpe] собираю сбалансированную выборку для обучения словаря ({vocab_size} токенов)...", flush=True)
        sample_chunks: list[str] = []
        if local_texts is not None:
            sample_chunks.extend(local_texts)
        else:
            for stream, cap_chars in (
                (_iter_fineweb_ru(token), 3_500_000),
                (_iter_simple_wiki_ru(token), 1_500_000),
                (_iter_pretrain_dialogues(token), 2_000_000),
            ):
                got_c = 0
                for doc in stream:
                    sample_chunks.append(doc)
                    got_c += len(doc)
                    if got_c >= cap_chars:
                        break
        if not sample_chunks:
            raise RuntimeError("Не удалось получить тексты для обучения BPE.")
        t_bpe = time.time()
        tok = QorBPE.train("\n\n".join(sample_chunks), vocab_size=vocab_size, sample_chars=0)
        tok.save(bpe_path)
        print(f"[bpe] обучен словарь {len(tok.vocab)} токенов за {time.time() - t_bpe:.1f}s", flush=True)
        del sample_chunks

    # 2. Потоковая запись tokens.bin (uint16) с дедупликацией
    dedup = BloomDedup(bits=1 << 26 if local_texts is None else 1 << 20)
    word_cache: dict[str, list[int]] = {}
    eos_id = tok.eos_id

    if local_texts is not None:
        streams: list[list] = [["local", iter(local_texts), 1.0]]
    else:
        streams = [
            ["ru_prose", _iter_fineweb_ru(token), 0.55],
            ["ru_wiki_intro", _iter_simple_wiki_ru(token), 0.20],
            ["ru_chat_flow", _iter_pretrain_dialogues(token), 0.25],
        ]
    toks_by_src: dict[str, int] = {s[0]: 0 for s in streams}

    total_tokens = 0
    docs_count = 0
    dups_skipped = 0
    next_report = max(5_000_000, target_tokens // 10)

    print(f"[pretrain-data] сборка {target_tokens:,} токенов -> {bin_path} ...", flush=True)
    with open(bin_path, "wb") as bf:
        while total_tokens < target_tokens and streams:
            batch: list[tuple[str, str]] = []
            while len(batch) < 1200 and streams:
                w_sum = sum(s[2] for s in streams)
                denom = max(1, total_tokens)
                best_i = max(
                    range(len(streams)),
                    key=lambda i: (streams[i][2] / w_sum) - (toks_by_src.get(streams[i][0], 0) / denom),
                )
                s_name, s_it, _ = streams[best_i]
                try:
                    doc = next(s_it)
                except StopIteration:
                    streams.pop(best_i)
                    continue
                except Exception as exc:
                    print(f"[data] поток {s_name} остановлен ({exc})", flush=True)
                    streams.pop(best_i)
                    continue

                if local_texts is None and dedup.seen(doc):
                    dups_skipped += 1
                    continue
                batch.append((doc, s_name))
                docs_count += 1

            if not batch:
                break

            rng.shuffle(batch)
            if len(word_cache) > 300_000:
                word_cache.clear()

            buf_ids: list[int] = []
            for doc, s_name in batch:
                ids = tok.encode(doc, cache=word_cache)
                if not ids:
                    continue
                if ids[-1] != eos_id:
                    ids.append(eos_id)
                buf_ids.extend(ids)
                toks_by_src[s_name] = toks_by_src.get(s_name, 0) + len(ids)

            if not buf_ids:
                continue

            arr = np.asarray(buf_ids, dtype=np.uint16)
            if total_tokens + arr.size > target_tokens:
                arr = arr[: target_tokens - total_tokens]
            bf.write(arr.tobytes())
            total_tokens += int(arr.size)

            if total_tokens >= next_report or total_tokens >= target_tokens:
                el = max(1e-6, time.time() - t0)
                print(
                    f"  [{total_tokens / 1e6:6.1f}M / {target_tokens / 1e6:.0f}M tok] "
                    f"docs={docs_count:,} | dedup={dups_skipped:,} | {total_tokens / el / 1e6:.2f}M tok/s",
                    flush=True,
                )
                while next_report <= total_tokens:
                    next_report += max(5_000_000, target_tokens // 10)

    # 3. Сборка разговорного SFT без шаблонов
    n_sft = build_sft_conversations(
        out_jsonl=sft_path,
        target_conversations=sft_conversations,
        seed=seed,
        local_dialogues=local_dialogues,
    )

    meta = {
        "total_tokens": total_tokens,
        "target_tokens": target_tokens,
        "vocab_size": len(tok.vocab),
        "docs_encoded": docs_count,
        "duplicates_skipped": dups_skipped,
        "sources_tokens": toks_by_src,
        "sft_conversations": n_sft,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
