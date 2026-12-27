"""Очистка, загрузка, токенизация и packing. Импорт не требует torch."""
import ast, collections, glob, hashlib, json, random, re, time, warnings
from pathlib import Path

import numpy as np

from .dialogues import oasst_dialogues
from .probes import prompt_key, reserved_question
from .tokenizer import ROLES, normalize
from .utils import ROOT, log, read_json, write_json

ROLE_MAP = {"human": "user", "gpt": "assistant", "bot": "assistant"}
BAD_LABELS = {"bad", "wrong", "incorrect", "trash"}
# чужие модели и компании: диалоги с ними учили бы Luna называть себя Claude/GPT
IDENTITY_RE = re.compile(r"\b(Anthropic|OpenAI|ChatGPT|GPT-?\d|Claude|Gemini|Mistral|Qwen|DeepSeek|Saiga|Vikhr)\b", re.I)


class DatasetUnavailable(RuntimeError):
    pass


def clean_document(text, min_chars=200, max_chars=20000):
    if not isinstance(text, str):
        return None
    text = normalize(text[:max_chars])
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < min_chars or is_repetitive(text):
        return None
    return text


def is_repetitive(text, min_words=50):
    """Зацикленный текст: почти одинаковые строки или один и тот же 4-грамм снова и снова."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) >= 8 and len(set(lines)) / len(lines) < 0.3:
        return True
    words = text.split()
    if len(words) < min_words:
        return False
    # Частота 4-граммы не может превышать частоту первого слова.
    if max(collections.Counter(words).values()) * 5 <= len(words):
        return False
    grams = collections.Counter(zip(words, words[1:], words[2:], words[3:]))
    return grams.most_common(1)[0][1] / len(words) > 0.2


def digest(text) -> int:
    key = " ".join(text.lower().split()).encode()
    return int.from_bytes(hashlib.sha1(key).digest()[:8], "big")


def is_validation(h, fraction) -> bool:
    return (h % 100000) < int(fraction * 100000)


def to_messages(row, intro_input=False):
    """messages / conversations / alpaca -> [{role, content}] или None, если пример негоден."""
    if str(row.get("label") or "").lower() in BAD_LABELS:
        return None
    turns = row.get("messages") or row.get("conversations") or row.get("conversation")
    if turns is None and row.get("query") and row.get("response"):  # MetaMathQA
        turns = [{"role": "user", "content": row["query"]}, {"role": "assistant", "content": row["response"]}]
    if turns is None:
        if not row.get("instruction") or not row.get("output"):
            return None
        extra = row.get("input") or ""
        answer = row["output"]
        if intro_input:  # в этом датасете input — начало ответа, а не часть вопроса
            answer, extra = f"{extra}\n{answer}" if extra else answer, ""
        extra = "" if extra.strip() in ("<noinput>", "") else "\n\n" + extra
        turns = [{"role": "user", "content": row["instruction"] + extra},
                 {"role": "assistant", "content": answer}]
    out = []
    for m in turns:
        role = m.get("role") or m.get("from")
        role = ROLE_MAP.get(role, role)
        content = normalize(str(m.get("content") or m.get("value") or "")).strip()
        if role not in ROLES or not content:
            return None  # не склеиваем диалог с дырой
        out.append({"role": role, "content": content})
    body = out[1:] if out and out[0]["role"] == "system" else out
    if len(body) < 2 or len(body) % 2 or any(
            m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(body)):
        return None
    return out


def pretrain_doc(src, row, d):
    """Документ для предобучения: str (обычный текст), list (диалог) или None, если отбросить."""
    topic = row.get("topic")
    if src.get("topics") and topic not in src["topics"]:
        return None
    if topic in src.get("skip_topics", ()):
        return None
    if src.get("format") != "chat":
        return clean_document(row.get(src["field"]), d["min_chars"], d["max_chars"])
    if row.get("has_reasoning"):
        return None
    msgs = to_messages(row)
    if msgs is None or msgs[0]["role"] == "system":  # чужие системные промпты ломают личность и формат
        return None
    text = doc_text(msgs)
    if any(reserved_question(m["content"]) for m in msgs if m["role"] == "user"):
        return None
    if "<think>" in text or IDENTITY_RE.search(text):
        return None
    if any(m["role"] == "assistant" and is_repetitive(m["content"]) for m in msgs):
        return None
    return msgs


def doc_text(doc):
    return doc if isinstance(doc, str) else "\n".join(m["content"] for m in doc)


def encode_doc(tok, doc):
    """<s> текст </s>; диалог — в ChatML (те же токены, что в SFT и при общении)."""
    if isinstance(doc, str):
        return [tok.bos_id] + tok.encode(doc) + [tok.eos_id]
    return tok.chat_example(doc)[0] + [tok.eos_id]


def open_stream(path, config=None, file=None, skip=0):
    """Только скачивание датасетов с Hugging Face (streaming). Ничего не публикуется."""
    import os
    from datasets import load_dataset
    token = os.environ.get("HF_TOKEN") or None
    try:
        if file:
            ds = load_dataset("json", data_files=f"hf://datasets/{path}/{file}",
                              split="train", streaming=True, token=token)
        else:
            ds = load_dataset(path, config, split="train", streaming=True, token=token)
        return iter(ds.skip(skip) if skip else ds)
    except Exception as e:
        raise DatasetUnavailable(
            f"Источник '{path}' ({config or file or 'default'}) недоступен: {type(e).__name__}: {e}\n"
            "Замена НЕ выполняется автоматически. Проверьте сеть (Kaggle: Internet ON) и HF_TOKEN. "
            "Альтернативу (например, другую конфигурацию или дамп) впишите в configs/*.yaml сами.") from e


def iter_local(pattern):
    """Свои примеры из data/mini/*.jsonl: одна строка = один JSON с полем messages."""
    files = sorted(glob.glob(str(ROOT / pattern)))
    if not files:
        raise DatasetUnavailable(f"нет файлов по маске {pattern}")
    for name in files:
        with open(name, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as e:
                        raise DatasetUnavailable(f"{name}:{n}: неверный JSON ({e})") from e


def iter_rows(path, config=None, file=None, retries=5, *, skip=0):
    n = skip
    attempt = 0
    stream = open_stream(path, config, file, skip=skip)
    while True:
        try:
            row = next(stream)
        except StopIteration:
            return
        except Exception as e:
            attempt += 1
            if attempt > retries:
                raise DatasetUnavailable(f"{path}: поток прерван после {retries} повторов: {e}") from e
            log(f"  сетевая ошибка {path}: {e}; повтор {attempt}")
            time.sleep(5 * attempt)
            stream = open_stream(path, config, file, skip=n)
            continue
        attempt = 0
        n += 1
        yield row


def token_quotas(total, sources):
    shares = [s["share"] for s in sources]
    if abs(sum(shares) - 1) > 1e-6:
        raise ValueError("сумма share должна быть 1.0")
    q = [int(total * s) for s in shares]
    q[0] += total - sum(q)
    return q


def _encoded_rows(rows, src, d, tok, seen, start):
    """Пакетный BPE с сохранением порядка и точной позиции при возобновлении."""
    batch = getattr(tok, "encode_batch", None) if src.get("format") != "chat" else None
    pending = []
    queued = set()

    def drain():
        enc = batch([doc for _, _, doc in pending])
        for (pos, h, _), tokens in zip(pending, enc, strict=True):
            yield pos, h, [tok.bos_id] + tokens + [tok.eos_id]
        pending.clear()
        queued.clear()

    for pos, row in enumerate(rows, start + 1):
        doc = pretrain_doc(src, row, d)
        if doc is None:
            continue
        h = digest(doc_text(doc))
        if h in seen or h in queued:
            continue
        if batch is None:
            yield pos, h, encode_doc(tok, doc)
        else:
            pending.append((pos, h, doc))
            queued.add(h)
            if len(pending) == 128:
                yield from drain()
    if pending:
        yield from drain()


def prepare_pretrain(cfg, tok, out_dir):
    """Шарды uint16. Каждый документ: <s> text </s>. Возобновляется с последнего шарда."""
    d = cfg["pretraining"]["data"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = read_json(out / "state.json", {})
    quotas = token_quotas(d["train_tokens"], d["sources"])
    if all(state.get(src["name"], {}).get("done") for src in d["sources"]):
        summary = read_json(out / "summary.json")
        if summary:
            return summary
    seen = set()
    for f in out.glob("*.hashes.npy"):
        seen.update(np.load(f).tolist())
    for src, quota in zip(d["sources"], quotas):
        s = state.setdefault(src["name"], {"rows": 0, "tokens": 0, "shards": 0,
                                           "val_tokens": 0, "done": False})
        if s["done"]:
            continue
        rows = iter_rows(src["path"], src.get("config"), skip=s["rows"])
        buf, val, hashes, nbuf = [], [], [], 0

        def flush(final):
            nonlocal buf, val, hashes, nbuf
            k = f"{src['name']}_{s['shards']:04d}"
            for prefix, chunks in (("train", buf), ("val", val)):
                if chunks:
                    np.concatenate(chunks).astype(np.uint16).tofile(out / f"{prefix}_{k}.bin")
            np.save(out / f"{k}.hashes.npy", np.array(hashes, dtype=np.uint64))
            s["tokens"] += nbuf
            s["val_tokens"] += sum(len(x) for x in val)
            s["shards"] += 1
            s["done"] = final
            write_json(out / "state.json", state)
            log(f"  {src['name']}: {s['tokens'] / 1e6:.1f}/{quota / 1e6:.0f}M токенов")
            buf, val, hashes, nbuf = [], [], [], 0

        # Учитываем только записанные документы. Очередь BPE может читать вперёд.
        # После достижения квоты не переносим хеши прочитанных вперёд строк.
        for pos, h, tokens in _encoded_rows(rows, src, d, tok, seen, s["rows"]):
            s["rows"] = pos
            seen.add(h)
            hashes.append(h)
            ids = np.asarray(tokens, dtype=np.uint16)
            if is_validation(h, d["val_fraction"]):
                val.append(ids)
                continue
            ids = ids[: quota - s["tokens"] - nbuf]  # точная квота по токенам
            buf.append(ids)
            nbuf += len(ids)
            if s["tokens"] + nbuf >= quota:
                flush(True)
                break
            if nbuf >= d["shard_tokens"]:
                flush(False)
        if not s["done"]:
            raise DatasetUnavailable(f"{src['name']}: данные кончились на {s['tokens'] + nbuf} из {quota} токенов")
    total = sum(state[x["name"]]["tokens"] for x in d["sources"])
    summary = {"train_tokens": total, "sources": {
        x["name"]: {**state[x["name"]], "share": state[x["name"]]["tokens"] / total} for x in d["sources"]}}
    write_json(out / "summary.json", summary)
    return summary


def balance_indices(langs, targets, seed):
    """Какие примеры повторить, чтобы у языков сравнялись токены ответов."""
    totals = {}
    for lang, n in zip(langs, targets):
        totals[lang] = totals.get(lang, 0) + n
    before = dict(totals)
    spoken = [x for x in ("en", "ru") if x in totals]
    goal = max(totals[x] for x in spoken)
    rng = random.Random(seed)
    extra, repeats = [], {}
    for lang in spoken:  # код не повторяется и не поднимается до уровня языков
        pool = [i for i, x in enumerate(langs) if x == lang]
        order, added = [], 0
        while totals[lang] < goal:
            if not order:
                order = rng.sample(pool, len(pool))
            i = order.pop()
            extra.append(i)
            totals[lang] += targets[i]
            added += 1
        repeats[lang] = added
    return extra, {"before": before, "after": totals, "repeated_examples": repeats}


PYTHON_BLOCK = re.compile(r"^```(?:python|py|python3)[ \t]*\n(.*?)^```", re.M | re.S | re.I)


def valid_python_blocks(text):
    """Check explicitly marked Python examples without executing dataset code."""
    for code in PYTHON_BLOCK.findall(text):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                if not ast.parse(code).body:
                    return False
        except (SyntaxError, ValueError, RecursionError):
            return False
    return True


SALUTATION = re.compile(
    r"^((?:привет|здравствуй(?:те)?|добр(?:ый (?:день|вечер)|ое утро))[,!.?]+)\s+", re.I)


def with_salutation(messages, src, openings, rng, probability):
    """Vary the first user input only. Call after splitting, on training rows only."""
    first = int(messages[0]["role"] == "system")
    question = messages[first]["content"]
    opening = SALUTATION.match(question)
    if opening:
        if src.get("format") == "oasst" and opening[1] not in openings:
            openings.append(opening[1])
        return None
    if (not openings or src["lang"] != "ru" or len(question) < 20
            or not re.match("[А-Яа-яЁё]", question) or rng.random() >= probability):
        return None
    text = rng.choice(openings) + " " + question
    if reserved_question(text):
        return None
    variant = list(messages)
    variant[first] = dict(role="user", content=text)
    return variant


def prepare_sft(cfg, tok, out_dir):
    d = cfg["sft"]["data"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        return read_json(out / "summary.json")
    limit_len = cfg["model"]["max_seq_len"] + 1
    splits = {"train": ([], []), "val": ([], [])}
    lengths = {"train": [], "val": []}
    seen, stats = set(), {}
    train_langs = []
    rng = random.Random(cfg["seed"])
    system = ["You are a helpful assistant.", "Ты полезный ассистент."]
    # Collect only generic salutations, never names or free-form snippets.
    openings = []
    prefix_rng = random.Random(cfg["seed"] + 1)
    answer_counts = collections.Counter()
    answer_splits = {}
    for src in d["sources"]:
        limit = d.get("max_examples_override") or src["max_examples"]
        st = stats[src["name"]] = dict(kept=0, invalid=0, too_long=0, duplicate=0,
                                       repetitive=0, identity=0, invalid_python=0,
                                       repeated_answer=0, multi_turn=0, reserved=0, prefixed=0)
        train_only = bool(src.get("local"))
        if train_only:
            rows_iter = iter_local(src["local"])
        else:
            rows_iter = iter_rows(src["path"], src.get("config"), src.get("file"))
            if src.get("format") == "oasst":
                rows_iter = oasst_dialogues(rows_iter, src["lang"])
        for row in rows_iter:
            if st["kept"] >= limit:
                break
            msgs = to_messages(row, src.get("intro_input", False))
            if msgs is None:
                st["invalid"] += 1
                continue
            if any(m["role"] == "assistant" and is_repetitive(m["content"]) for m in msgs):
                st["repetitive"] += 1
                continue
            if not train_only and IDENTITY_RE.search(doc_text(msgs)):
                st["identity"] += 1
                continue
            if any(reserved_question(m["content"]) for m in msgs if m["role"] == "user"):
                st["reserved"] += 1
                continue
            # Keep complete pairs that fit. Never truncate a reply or drop its question.
            add_system = msgs[0]["role"] != "system" and rng.random() < d["system_prob"]
            if add_system:
                lang = 1 if re.search("[а-яА-Я]", msgs[0]["content"]) else 0
                msgs = [{"role": "system", "content": system[lang]}] + msgs
            ids, labels = tok.chat_example(msgs)
            while len(ids) > limit_len and len(msgs) >= 4:
                msgs = msgs[:-2]
                ids, labels = tok.chat_example(msgs)
            if len(ids) > limit_len:
                st["too_long"] += 1
                continue
            body = msgs[1:] if msgs[0]["role"] == "system" else msgs
            h = digest(doc_text(body))
            if h in seen:
                st["duplicate"] += 1
                continue
            replies = doc_text(body[1::2])
            if not valid_python_blocks(replies):
                st["invalid_python"] += 1
                continue
            # Keep alternate replies to the same question on the same side of the split.
            question = digest(prompt_key(SALUTATION.sub("", body[0]["content"])))
            split = "train" if train_only or not is_validation(question, d["val_fraction"]) else "val"
            # Limit boilerplate while allowing common short replies like "yes" or "42".
            if len(replies) >= 80 or train_only:
                key = digest(replies)
                if answer_counts[key] >= 2 or answer_splits.get(key, split) != split:
                    st["repeated_answer"] += 1
                    continue
                answer_counts[key] += 1
                answer_splits[key] = split
            if split == "train":
                variant = with_salutation(msgs, src, openings, prefix_rng, d.get("salutation_prob", 0))
                if variant is not None:
                    new_ids, new_labels = tok.chat_example(variant)
                    if len(new_ids) <= limit_len:
                        ids, labels = new_ids, new_labels
                        st["prefixed"] += 1
            seen.add(h)
            st["multi_turn"] += int(len(body) >= 4)
            for _ in range(src.get("repeat", 1) if train_only else 1):
                splits[split][0].append(np.array(ids, dtype=np.uint16))
                splits[split][1].append(np.array(labels, dtype=np.int32))
                lengths[split].append(len(ids))
                if split == "train":
                    train_langs.append(src["lang"])
            st["kept"] += 1
        if st["kept"] == 0:
            raise DatasetUnavailable(f"{src['name']}: ни одного пригодного примера (формат изменился?) {st}")
        log(f"  SFT {src['name']}: {st}")
    balance = None
    if d.get("balance_languages") and splits["train"][0]:
        extra, balance = balance_indices(
            train_langs, [int((y != -100).sum()) for y in splits["train"][1]], cfg["seed"])
        for i in extra:
            splits["train"][0].append(splits["train"][0][i])
            splits["train"][1].append(splits["train"][1][i])
            lengths["train"].append(lengths["train"][i])
        log(f"  баланс языков SFT: {balance}")
    for name, (ids, labels) in splits.items():
        if not ids:
            raise DatasetUnavailable(f"пустой SFT split: {name}")
        np.save(out / f"{name}_ids.npy", np.concatenate(ids))
        np.save(out / f"{name}_labels.npy", np.concatenate(labels))
        np.save(out / f"{name}_len.npy", np.array(lengths[name], dtype=np.int64))
    summary = {"examples": {k: len(v) for k, v in lengths.items()}, "sources": stats,
               "language_balance": balance}
    write_json(out / "summary.json", summary)
    return summary


class PretrainData:
    """Непересекающиеся блоки по seq+1 токенов."""
    def __init__(self, folder, split, seq):
        files = sorted(Path(folder).glob(f"{split}_*.bin"))
        if not files:
            raise FileNotFoundError(f"нет {split}-шардов в {folder}")
        self.files, self.seq = [str(f) for f in files], seq
        counts = [f.stat().st_size // 2 // (seq + 1) for f in files]
        self.cum = np.cumsum([0] + counts)
        self._maps = {}

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, i):
        import torch
        k = int(np.searchsorted(self.cum, i, side="right")) - 1
        if k not in self._maps:
            self._maps[k] = np.memmap(self.files[k], dtype=np.uint16, mode="r")
        o = (i - int(self.cum[k])) * (self.seq + 1)
        x = torch.from_numpy(self._maps[k][o:o + self.seq + 1].astype(np.int64))
        return x[:-1], x[1:]

    def targets(self, indices):
        return len(indices) * self.seq

    def step_indices(self, step, batch, seed):
        per_epoch = len(self) // batch
        if per_epoch == 0:
            raise ValueError("данных меньше одного batch")
        epoch, j = divmod(step, per_epoch)
        perm = _perm(len(self), seed + epoch)
        return perm[j * batch:(j + 1) * batch].tolist()


class SftData:
    def __init__(self, folder, split):
        f = Path(folder)
        self.ids = np.load(f / f"{split}_ids.npy", mmap_mode="r")
        self.labels = np.load(f / f"{split}_labels.npy", mmap_mode="r")
        self.len = np.load(f / f"{split}_len.npy")
        self.off = np.concatenate([[0], np.cumsum(self.len)])
        self.ntargets = np.add.reduceat((self.labels != -100).astype(np.int64), self.off[:-1])
        self._order = None

    def __len__(self):
        return len(self.len)

    def __getitem__(self, i):
        import torch
        a, b = self.off[i], self.off[i + 1]
        x = torch.from_numpy(self.ids[a:b].astype(np.int64))
        y = torch.from_numpy(self.labels[a:b].astype(np.int64))
        return x[:-1], y[1:]

    def targets(self, indices):
        # первый токен (BOS) никогда не является целью, сдвиг не теряет целей
        return int(self.ntargets[indices].sum())

    def step_indices(self, step, batch, seed):
        per_epoch = len(self) // batch
        if per_epoch == 0:
            raise ValueError("примеров меньше одного batch")
        epoch, j = divmod(step, per_epoch)
        if self._order is None or self._order[0] != (epoch, batch, seed):
            rng = np.random.default_rng(seed + epoch)
            perm = rng.permutation(len(self))[: per_epoch * batch]
            chunk = batch * 50  # близкие длины в одном batch -> меньше padding
            perm = np.concatenate([c[np.argsort(self.len[c], kind="stable")]
                                   for c in (perm[i:i + chunk] for i in range(0, len(perm), chunk))])
            batches = perm.reshape(per_epoch, batch)
            rng.shuffle(batches)
            self._order = ((epoch, batch, seed), batches)
        return self._order[1][j].tolist()


_PERMS = {}


def _perm(n, seed):
    if (n, seed) not in _PERMS:
        _PERMS.clear()
        _PERMS[(n, seed)] = np.random.default_rng(seed).permutation(n)
    return _PERMS[(n, seed)]


def collate(samples):
    """Right padding; метки padding = -100 и не входят в loss."""
    import torch
    from torch.nn.utils.rnn import pad_sequence
    x, y = zip(*samples)
    if all(t.size(0) == x[0].size(0) for t in x):
        return torch.stack(x), torch.stack(y)
    return (pad_sequence(x, batch_first=True, padding_value=2),
            pad_sequence(y, batch_first=True, padding_value=-100))
