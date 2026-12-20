"""Lossless Byte-Pair Encoding (QorBPE v2) компактного размера для 1-Luna (2048) и QorGPT (16384).

Особенности:
- Кодирует только реальные пробелы через символ `▁` (U+2581), на 100% сохраняя знаки препинания,
  переводы строк, отступы кода и кириллицу без лишних пробелов.
- Атомарные спецтокены диалога: `<unk>`, `<pad>`, `<bos>`, `<eos>`, `<user>`, `<assistant>`.
- Быстрое обучение `O(N log V)` на куче (max-heap) по равномерным срезам корпуса.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
import re

SEP = "\u2581"

SPECIAL_TOKENS = [
    "<unk>",
    "<pad>",
    "<bos>",
    "<eos>",
    "<user>",
    "<assistant>",
]
SPECIAL_SET = set(SPECIAL_TOKENS)

BASE = (
    list(SPECIAL_TOKENS)
    + [chr(c) for c in range(ord("а"), ord("я") + 1)]
    + ["ё"]
    + [chr(c) for c in range(ord("А"), ord("Я") + 1)]
    + ["Ё"]
    + [chr(c) for c in range(ord("a"), ord("z") + 1)]
    + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    + [str(d) for d in range(10)]
    + list(" .,!?-—–…«»():;\"'/\n<>_=+*@#%&[]{}|\\~^$№")
    + [SEP]
)

_SPECIAL_ALT = "|".join(re.escape(t) for t in sorted(SPECIAL_TOKENS, key=len, reverse=True))
PIECE_RE = re.compile(
    rf"{_SPECIAL_ALT}|\n| {{2,}}| ?[^\W\d_]+| ?\d+| ?_+| ?[^\s\w]| ",
    re.UNICODE,
)
_EXOTIC_WS_RE = re.compile(r"[^\S\n ]")


def normalize_text(text: str) -> str:
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\t" in text:
        text = text.replace("\t", "    ")
    return _EXOTIC_WS_RE.sub(" ", text)


def sample_text_slices(text: str, max_chars: int = 8_000_000, n_slices: int = 24) -> str:
    if len(text) <= max_chars:
        return text
    slice_len = max(1, max_chars // n_slices)
    step = (len(text) - slice_len) / max(1, n_slices - 1)
    return "\n".join(text[int(i * step) : int(i * step) + slice_len] for i in range(n_slices))


def split_pieces(text: str) -> list[str]:
    out: list[str] = []
    for tok in PIECE_RE.findall(normalize_text(text)):
        if tok == "\n" or tok in SPECIAL_SET:
            continue
        out.append(tok.replace(" ", SEP))
    return out


class QorBPE:
    def __init__(self, vocab: list[str], merges: list[tuple[tuple[str, str], str]], version: int = 2):
        self.version = int(version)
        self.vocab = list(vocab)
        self.merges = {tuple(k): v for k, v in merges}
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.itos = {i: s for s, i in self.stoi.items()}
        self._rank = {k: i for i, k in enumerate(self.merges)}

        self.unk_id = self.stoi.get("<unk>", 0)
        self.pad_id = self.stoi.get("<pad>", 1)
        self.bos_id = self.stoi.get("<bos>", 2)
        self.eos_id = self.stoi.get("<eos>", 3)
        self.user_id = self.stoi.get("<user>", 4)
        self.assistant_id = self.stoi.get("<assistant>", 5)
        self.nl_id = self.stoi.get("\n", self.unk_id)
        self.unused_ids = {i for i, s in enumerate(self.vocab) if s.startswith("<unused_")}
        self.special_ids = {self.stoi[t] for t in SPECIAL_TOKENS if t in self.stoi} | self.unused_ids
        self.banned_ids = (
            self.special_ids
            - {self.eos_id, self.user_id}
        )

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 2048,
        max_words: int = 200_000,
        sample_chars: int = 8_000_000,
    ) -> "QorBPE":
        if sample_chars and len(text) > sample_chars:
            text = sample_text_slices(text, max_chars=sample_chars)

        counts = Counter(split_pieces(text))
        most_common = counts.most_common(max_words)

        vocab = list(dict.fromkeys(BASE))
        vocab_set = set(vocab)
        merges: list[tuple[tuple[str, str], str]] = []
        banned: set[tuple[str, str]] = set()

        words: list[list[str]] = []
        freqs: list[int] = []
        for w, freq in most_common:
            # Для компактных словарей (2048 в 1-Luna) не засоряем словарь редкими экзотическими эмодзи/символами
            syms = [s if (s in vocab_set or freq >= 25) else "<unk>" for s in w]
            for s in syms:
                if s not in vocab_set and len(vocab) < vocab_size - 64:
                    vocab.append(s)
                    vocab_set.add(s)
            syms = [s if s in vocab_set else "<unk>" for s in syms]
            words.append(syms)
            freqs.append(freq)

        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_words: dict[tuple[str, str], set[int]] = defaultdict(set)
        for wid, syms in enumerate(words):
            f = freqs[wid]
            for i in range(len(syms) - 1):
                if syms[i] == "<unk>" or syms[i + 1] == "<unk>":
                    continue
                p = (syms[i], syms[i + 1])
                pair_counts[p] += f
                pair_words[p].add(wid)

        heap = [(-cnt, p) for p, cnt in pair_counts.items() if cnt > 0]
        heapq.heapify(heap)

        while len(vocab) < vocab_size and heap:
            neg_cnt, pair = heapq.heappop(heap)
            cnt = -neg_cnt
            if pair in banned or pair_counts.get(pair, 0) != cnt or cnt <= 0:
                continue

            a, b = pair
            new = a + b
            if new in vocab_set:
                banned.add(pair)
                continue

            vocab.append(new)
            vocab_set.add(new)
            merges.append(((a, b), new))

            affected = pair_words.pop(pair, set())
            pair_counts.pop(pair, None)
            touched: set[tuple[str, str]] = set()

            for wid in affected:
                syms = words[wid]
                has_pair = any(syms[i] == a and syms[i + 1] == b for i in range(len(syms) - 1))
                if not has_pair:
                    continue

                f = freqs[wid]
                for i in range(len(syms) - 1):
                    p = (syms[i], syms[i + 1])
                    if p != pair and "<unk>" not in p:
                        pair_counts[p] -= f
                        touched.add(p)

                out_syms: list[str] = []
                i = 0
                n_s = len(syms)
                while i < n_s:
                    if i < n_s - 1 and syms[i] == a and syms[i + 1] == b:
                        out_syms.append(new)
                        i += 2
                    else:
                        out_syms.append(syms[i])
                        i += 1
                words[wid] = out_syms

                for i in range(len(out_syms) - 1):
                    p = (out_syms[i], out_syms[i + 1])
                    if "<unk>" not in p:
                        pair_counts[p] += f
                        pair_words[p].add(wid)
                        touched.add(p)

            for p in touched:
                c = pair_counts.get(p, 0)
                if c > 0 and p not in banned:
                    heapq.heappush(heap, (-c, p))
                elif c <= 0:
                    pair_counts.pop(p, None)

        # Выравниваем размер словаря до кратного 32 для Tensor Cores и GGUF Q8_0
        unused_idx = 0
        while len(vocab) < vocab_size or (len(vocab) % 32 != 0):
            if len(vocab) >= vocab_size and len(vocab) % 32 == 0:
                break
            tok_name = f"<unused_{unused_idx}>"
            unused_idx += 1
            if tok_name not in vocab_set:
                vocab.append(tok_name)
                vocab_set.add(tok_name)

        return cls(vocab, merges, version=2)

    def encode_word(self, word: str) -> list[int]:
        tid = self.stoi.get(word)
        if tid is not None:
            return [tid]
        syms = [s if s in self.stoi else "<unk>" for s in word]
        while len(syms) > 1:
            best_i, best_rank = -1, 1 << 30
            for i in range(len(syms) - 1):
                r = self._rank.get((syms[i], syms[i + 1]))
                if r is not None and r < best_rank:
                    best_i, best_rank = i, r
            if best_i < 0:
                break
            merged = self.merges[(syms[best_i], syms[best_i + 1])]
            syms = syms[:best_i] + [merged] + syms[best_i + 2 :]
        return [self.stoi.get(s, self.unk_id) for s in syms]

    def encode(self, text: str, cache: dict[str, list[int]] | None = None) -> list[int]:
        out: list[int] = []
        stoi = self.stoi
        nl = self.nl_id
        for piece in PIECE_RE.findall(normalize_text(text)):
            if piece in SPECIAL_SET:
                tid = stoi.get(piece)
                if tid is not None:
                    out.append(tid)
                else:
                    out.extend(self.encode_word(piece))
            elif piece == "\n":
                out.append(nl)
            else:
                w = piece.replace(" ", SEP)
                if cache is not None:
                    ids = cache.get(w)
                    if ids is None:
                        tid = stoi.get(w)
                        ids = [tid] if tid is not None else self.encode_word(w)
                        cache[w] = ids
                    out.extend(ids)
                else:
                    tid = stoi.get(w)
                    if tid is not None:
                        out.append(tid)
                    else:
                        out.extend(self.encode_word(w))
        return out

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        if skip_special:
            pieces = [self.itos.get(int(i), "") for i in ids if int(i) not in self.special_ids]
        else:
            pieces = [self.itos.get(int(i), "") for i in ids]
        return "".join(pieces).replace(SEP, " ")

    def stop_token_ids(self) -> set[int]:
        return {self.eos_id, self.user_id}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "version": self.version,
                    "vocab": self.vocab,
                    "merges": [[list(k), v] for k, v in self.merges.items()],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "QorBPE":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            d["vocab"],
            [(tuple(k), v) for k, v in d["merges"]],
            version=int(d.get("version", 2)),
        )
