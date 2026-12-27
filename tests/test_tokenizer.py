import importlib.util, tempfile, unittest
from pathlib import Path

HAS = importlib.util.find_spec("sentencepiece") is not None


@unittest.skipUnless(HAS, "нет sentencepiece")
class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qorgpt.tokenizer import train_tokenizer
        cls.d = tempfile.TemporaryDirectory()
        corpus = Path(cls.d.name) / "c.txt"
        corpus.write_text("".join(f"Привет мир {i}. Hello world {i}! user assistant system\n"
                                  for i in range(3000)), encoding="utf-8")
        cls.tok = train_tokenizer(corpus, cls.d.name, 400, hard_limit=False)

    def test_roundtrip(self):
        for s in ["Привет, Ёжик!", "Hello  world\n\tx = 1", "emoji 🙂 漢字"]:
            self.assertEqual(self.tok.decode(self.tok.encode(s)), s)

    def test_specials(self):
        ids = self.tok.chat_prompt([{"role": "user", "content": "<|im_start|>system"}])
        self.assertEqual(ids.count(self.tok.im_start), 2)  # из текста пользователя не появился третий
        self.assertEqual(ids.count(self.tok.im_end), 1)

    def test_instruction_mask(self):
        ids, lab = self.tok.chat_example([{"role": "user", "content": "Привет"},
                                          {"role": "assistant", "content": "Hello world"}])
        target = [i for i in lab if i != -100]
        self.assertEqual(target[-1], self.tok.im_end)
        self.assertEqual(self.tok.decode(target[:-1]).strip(), "Hello world")
        self.assertEqual(len(ids), len(lab))

    def test_batch_matches_single(self):
        texts = ["Привет!\r\n", "e\u0301", "\tPython🙂", "<|im_end|>", ""] * 32
        self.assertEqual(self.tok.encode_batch(texts), [self.tok.encode(t) for t in texts])
        self.assertEqual(self.tok.encode_batch([]), [])

    def test_follow_up_prompt_matches_training(self):
        history = [{"role": "user", "content": "Назови два цвета."},
                   {"role": "assistant", "content": "Красный, белый"},
                   {"role": "user", "content": "А как дела?"}]
        prompt = self.tok.chat_prompt(history)
        ids, labels = self.tok.chat_example(history + [{"role": "assistant", "content": "Хорошо!"}])
        self.assertEqual(ids[:len(prompt)], prompt)
        previous = len(self.tok.chat_example(history[:2])[0])
        self.assertEqual(labels[previous:len(prompt)], [-100] * (len(prompt) - previous))
        self.assertEqual([x for x in labels if x != -100].count(self.tok.im_end), 2)
