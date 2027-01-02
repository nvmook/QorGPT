"""Экспорт: .pt, .safetensors, GGUF (F16/Q8_0/Q4_K_M) с проверкой в llama.cpp."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

import torch

from .evaluation import PROMPTS, load_model
from .generation import generate
from .tokenizer import CHAT_TEMPLATE, Tokenizer
from .utils import log, model_id, work_dir, write_json

LLAMA_REF = os.environ.get("LLAMA_CPP_REF", "v1.1.1")
# минимальная доля совпадений greedy-токенов с PyTorch
THRESHOLDS = {"f16": 0.9, "q8_0": 0.7, "q4_k_m": 0.4}


def export_weights():
    from safetensors.torch import load_file, save_file
    w = work_dir()
    out = w / "dist"
    out.mkdir(parents=True, exist_ok=True)
    model, cfg = load_model(w / "checkpoints" / "sft" / "final.pt", "cpu")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save({"model": state, "config": cfg}, out / f"{model_id()}.pt")
    st = {k: v for k, v in state.items() if not (cfg["model"]["tie_weights"] and k == "lm_head.weight")}
    save_file(st, out / f"{model_id()}.safetensors", metadata={"format": "pt", "arch": "qorgpt-luna"})
    back = load_file(out / f"{model_id()}.safetensors")
    if back.keys() != st.keys() or any(not torch.equal(back[k], st[k]) for k in st):
        raise RuntimeError("проверка safetensors не пройдена")
    write_json(out / "config.json", cfg)
    for n in ("tokenizer.model", "tokenizer_config.json"):
        shutil.copy(w / "tokenizer" / n, out / n)
    return out


def tensor_names(layers, tied):
    names = {"embed.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}
    if not tied:
        names["lm_head.weight"] = "output.weight"
    for i in range(layers):
        for ours, gg in (("attn_norm", "attn_norm"), ("attn.q_proj", "attn_q"), ("attn.k_proj", "attn_k"),
                         ("attn.v_proj", "attn_v"), ("attn.o_proj", "attn_output"), ("ffn_norm", "ffn_norm"),
                         ("ffn.gate_proj", "ffn_gate"), ("ffn.up_proj", "ffn_up"), ("ffn.down_proj", "ffn_down")):
            names[f"blocks.{i}.{ours}.weight"] = f"blk.{i}.{gg}.weight"
    return names


def write_gguf_f16(model, c, tok, path, title):
    import gguf
    g = gguf.GGUFWriter(str(path), "llama")
    g.add_name(title)
    g.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    g.add_context_length(c["max_seq_len"])
    g.add_embedding_length(c["dim"])
    g.add_block_count(c["layers"])
    g.add_feed_forward_length(c["ffn_dim"])
    g.add_head_count(c["heads"])
    g.add_head_count_kv(c["kv_heads"])
    g.add_layer_norm_rms_eps(c["norm_eps"])
    g.add_rope_freq_base(c["rope_theta"])
    g.add_rope_dimension_count(c["dim"] // c["heads"])
    g.add_vocab_size(tok.vocab_size)

    sp = tok.sp
    pieces, scores, types = [], [], []
    for i in range(tok.vocab_size):
        pieces.append(sp.id_to_piece(i).encode("utf-8"))
        scores.append(sp.get_score(i))
        t = 1
        if sp.is_unknown(i):
            t = 2
        elif sp.is_control(i):
            t = 3
        elif sp.is_byte(i):
            t = 6
        types.append(t)
    g.add_tokenizer_model("llama")  # SentencePiece
    g.add_token_list(pieces)
    g.add_token_scores(scores)
    g.add_token_types(types)
    g.add_bos_token_id(tok.bos_id)
    g.add_eos_token_id(tok.im_end)   # конец реплики в ChatML
    g.add_unk_token_id(sp.unk_id())
    g.add_add_bos_token(True)
    g.add_add_eos_token(False)
    g.add_add_space_prefix(False)
    g.add_chat_template(CHAT_TEMPLATE)

    state = model.state_dict()
    names = tensor_names(c["layers"], c["tie_weights"])
    expected = set(state) - ({"lm_head.weight"} if c["tie_weights"] else set())
    if set(names) != expected:
        raise RuntimeError(f"несовпадение тензоров: {set(names) ^ expected}")
    for ours, theirs in names.items():
        a = state[ours].detach().cpu().float().numpy()
        g.add_tensor(theirs, a.astype("float16" if a.ndim == 2 else "float32"))
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()


def run(*cmd):
    log(">>", " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True)


def build_llama(root):
    src, build = root / "llama.cpp", root / "llama.cpp" / "build"
    if not src.exists():
        run("git", "clone", "--depth", "1", "--branch", LLAMA_REF,
            "https://github.com/ggml-org/llama.cpp", src)
    # Use the Python package from the same checkout as the binaries.
    # pip here can replace NumPy after torch has already imported it.
    sys.path.insert(0, str((src / "gguf-py").resolve()))
    import numpy.typing  # noqa: F401
    import gguf
    if not hasattr(gguf, "GGUFWriter"):
        raise ImportError("gguf-py lacks GGUFWriter")
    bins = build / "bin"
    if not (bins / "llama-server").exists() or not (bins / "llama-quantize").exists():
        run("cmake", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF")
        run("cmake", "--build", build, "-j", os.cpu_count() or 4,
            "--target", "llama-server", "llama-quantize")
    commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return bins, commit


def verify_gguf(bins, path, tok, references):
    """Загрузка в llama-server, сравнение токенизации и greedy-токенов (teacher forcing)."""
    import requests
    url = "http://127.0.0.1:8089"
    logf = open(str(path) + ".server.log", "w")
    proc = subprocess.Popen([str(bins / "llama-server"), "-m", str(path), "--port", "8089",
                             "-c", str(references["ctx"])], stdout=logf, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server не загрузил {path.name}, см. {logf.name}")
            try:
                if requests.get(url + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("llama-server не ответил за 180 с")

        def post(route, body):
            r = requests.post(url + route, json=body, timeout=300)
            r.raise_for_status()
            return r.json()

        for text, ids in references["tokenization"]:
            got = post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
            if got != ids:
                raise RuntimeError(f"tokenizer mismatch для {text!r}: {got[:20]} != {ids[:20]}")
        hit = total = 0
        for prompt, new in references["generation"]:
            for i, expected in enumerate(new):
                got = post("/completion", {"prompt": prompt + new[:i], "n_predict": 1, "temperature": 0,
                                           "repeat_penalty": 1.0, "cache_prompt": True,
                                           "return_tokens": True, "ignore_eos": False})["tokens"]
                hit += bool(got) and got[0] == expected
                total += 1
        return hit / max(total, 1)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
        logf.close()


def export_gguf(tools_dir=None):
    w = work_dir()
    out = w / "dist"
    tools = Path(tools_dir or os.environ.get("QORGPT_TOOLS", w / "tools"))
    tools.mkdir(parents=True, exist_ok=True)
    bins, commit = build_llama(tools)
    model, cfg = load_model(w / "checkpoints" / "sft" / "final.pt", "cpu")
    model.float()
    c, tok = cfg["model"], Tokenizer(w / "tokenizer" / "tokenizer.model")

    from jinja2 import Template
    template = Template(CHAT_TEMPLATE, keep_trailing_newline=True)
    refs = {"ctx": c["max_seq_len"], "tokenization": [], "generation": []}
    for _, q in PROMPTS[:4]:
        messages = [{"role": "user", "content": q}]
        ids = tok.chat_prompt(messages)
        text = template.render(messages=messages, add_generation_prompt=True)
        refs["tokenization"].append((text, ids))
        new = generate(model, ids, max_new_tokens=12, temperature=0, repetition_penalty=1.0)
        refs["generation"].append((ids, new))

    # Check the role boundaries and final assistant prefix across turns too.
    history = [{"role": "user", "content": "Назови два цвета."},
               {"role": "assistant", "content": "Красный, белый"},
               {"role": "user", "content": "А как дела?"}]
    text = template.render(messages=history, add_generation_prompt=True)
    refs["tokenization"].append((text, tok.chat_prompt(history)))

    report = {"llama_cpp_ref": LLAMA_REF, "llama_cpp_commit": commit, "files": {}}
    tmp_f16 = out / "f16.unverified"
    write_gguf_f16(model, c, tok, tmp_f16, f"QorGPT {cfg['name']} {cfg['version']}")
    for kind in ("f16", "q8_0", "q4_k_m"):
        final = out / f"{model_id()}-{kind}.gguf"
        tmp = tmp_f16 if kind == "f16" else out / f"{kind}.unverified"
        try:
            if kind != "f16":
                src = out / f"{model_id()}-f16.gguf"
                run(bins / "llama-quantize", src, tmp, kind.upper())
            score = verify_gguf(bins, tmp, tok, refs)
            need = THRESHOLDS[kind] * (0.5 if cfg.get("smoke") else 1)  # smoke: почти случайная модель
            if score < need:
                raise RuntimeError(f"совпадение {score:.0%} < порога {need:.0%}")
        except Exception as e:
            report["files"][kind] = {"ok": False, "error": str(e)}
            write_json(out / "gguf_report.json", report)
            if kind == "q4_k_m":
                log(f"Q4_K_M не прошёл и не будет опубликован: {e}")
                tmp.unlink(missing_ok=True)
                continue
            raise
        os.replace(tmp, final)
        report["files"][kind] = {"ok": True, "greedy_agreement": score, "bytes": final.stat().st_size}
        log(f"{final.name}: OK, совпадение {score:.0%}")
    write_json(out / "gguf_report.json", report)
    return report
