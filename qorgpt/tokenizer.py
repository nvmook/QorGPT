"""SentencePiece BPE + ChatML."""
import os, re, shutil, unicodedata
from pathlib import Path

from .utils import sha256_file, write_json

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
ROLES = ("system", "user", "assistant")
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")
CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                 "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def normalize(text: str) -> str:
    """Единая нормализация для подготовки данных и inference."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return _CONTROLS.sub("", text)


def train_tokenizer(corpus_path, out_dir, vocab_size, coverage=0.9995,
                    max_sentences=2_000_000, hard_limit=True):
    import sentencepiece as spm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(out_dir / "tokenizer_tmp")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path), model_prefix=prefix, vocab_size=vocab_size, model_type="bpe",
        character_coverage=coverage, byte_fallback=True, split_digits=True,
        add_dummy_prefix=False, remove_extra_whitespaces=False,
        normalization_rule_name="identity", unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
        control_symbols=[IM_START, IM_END], hard_vocab_limit=hard_limit,
        input_sentence_size=max_sentences, shuffle_input_sentence=True,
        num_threads=os.cpu_count() or 4)
    final = out_dir / "tokenizer.model"
    shutil.move(prefix + ".model", final)
    os.remove(prefix + ".vocab")
    tok = Tokenizer(final)
    write_json(out_dir / "tokenizer_config.json", {
        "type": "sentencepiece-bpe", "vocab_size": tok.vocab_size, "normalization": "NFC",
        "bos_id": tok.bos_id, "eos_id": tok.eos_id, "im_start_id": tok.im_start,
        "im_end_id": tok.im_end, "add_bos": True, "chat_template": CHAT_TEMPLATE,
        "sha256": sha256_file(final)})
    return tok


class Tokenizer:
    def __init__(self, model_file):
        import sentencepiece as spm
        self.path = str(model_file)
        self.sp = spm.SentencePieceProcessor(model_file=self.path)
        self.vocab_size = self.sp.vocab_size()
        self.bos_id, self.eos_id = self.sp.bos_id(), self.sp.eos_id()
        self.im_start, self.im_end = self.sp.piece_to_id(IM_START), self.sp.piece_to_id(IM_END)
        for i in (self.im_start, self.im_end):
            if not self.sp.is_control(i):
                raise ValueError("ChatML-токены не являются CONTROL")
        self._newline = self.encode("\n")
        self._assistant = self.encode("assistant\n")

    def encode(self, text):
        # CONTROL-токены из пользовательского текста НЕ распознаются (защита от инъекции ролей)
        return self.sp.encode(normalize(text))

    def encode_batch(self, texts):
        threads = min(4, os.cpu_count() or 1, len(texts))
        return self.sp.encode([normalize(t) for t in texts], num_threads=threads) if texts else []

    def decode(self, ids):
        return self.sp.decode([int(i) for i in ids])

    def message(self, role, content):
        if role not in ROLES:
            raise ValueError(f"неизвестная роль: {role}")
        return [self.im_start] + self.encode(f"{role}\n{content}") + [self.im_end] + self._newline

    def chat_prompt(self, messages):
        ids = [self.bos_id]
        for m in messages:
            ids += self.message(m["role"], m["content"])
        return ids + [self.im_start] + self._assistant

    def chat_example(self, messages):
        """ids и labels; цели (не -100) — только ответы assistant и их <|im_end|>."""
        ids, labels = [self.bos_id], [-100]
        for m in messages:
            part = self.message(m["role"], m["content"])
            lab = [-100] * len(part)
            if m["role"] == "assistant":
                tail = len(self._newline)
                body = part[1:1 + len(self._assistant)]
                # граница head/body берётся из полной токенизации строки
                head = 1 + _common_prefix(body, self._assistant)
                lab[head:len(part) - tail] = part[head:len(part) - tail]
            ids += part
            labels += lab
        return ids, labels


def _common_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n
