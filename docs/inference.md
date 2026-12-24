# Inference
    from qorgpt.evaluation import load_model   # для файлов с .sha256 (work/)
    from qorgpt.generation import generate
    from qorgpt.tokenizer import Tokenizer

    tok = Tokenizer("work/tokenizer/tokenizer.model")
    model, _ = load_model("work/checkpoints/sft/final.pt")
    ids = tok.chat_prompt([{"role": "user", "content": "Привет!"}])
    out = generate(model, ids, 128, (tok.eos_id, tok.im_end),
                   temperature=0.7, top_k=50, top_p=0.9, repetition_penalty=1.1)
    print(tok.decode(out))

Для файлов из релиза: `scripts/chat.py`, или GGUF в llama.cpp. Сверьте SHA256 с `manifest.json`.
Части: `cat file.part* > file`.
