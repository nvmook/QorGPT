"""Экспорт чекпойнтов QorGPT (`1-Luna` ~1.0M и др.) в формат GGUF (`qwen3`) для llama.cpp / Ollama / LM Studio / PocketPal AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import gguf
import torch

from qorgpt.model import QorGPT
from qorgpt.tokenizer import QorBPE, SPECIAL_SET

QORGPT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' and message['content'] %}"
    "{{ '<user>Система: ' + message['content'] + '\\n<assistant>Понятно.<eos>\\n' }}"
    "{% elif message['role'] == 'user' %}"
    "{{ '<user>' + message['content'] + '\\n<assistant>' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + '<eos>\\n' }}"
    "{% endif %}"
    "{% endfor %}"
)

FTYPE_MAP = {
    "f32": (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
    "f16": (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
    "q8_0": (gguf.LlamaFileType.MOSTLY_Q8_0, gguf.GGMLQuantizationType.Q8_0),
}


def _tensor_map(n_layer: int, tie_weights: bool) -> dict[str, str]:
    m = {
        "tok.weight": "token_embd.weight",
        "norm.weight": "output_norm.weight",
    }
    if not tie_weights:
        m["head.weight"] = "output.weight"
    for i in range(n_layer):
        m.update(
            {
                f"blocks.{i}.norm1.weight": f"blk.{i}.attn_norm.weight",
                f"blocks.{i}.attn.q_proj.weight": f"blk.{i}.attn_q.weight",
                f"blocks.{i}.attn.q_norm.weight": f"blk.{i}.attn_q_norm.weight",
                f"blocks.{i}.attn.k_proj.weight": f"blk.{i}.attn_k.weight",
                f"blocks.{i}.attn.k_norm.weight": f"blk.{i}.attn_k_norm.weight",
                f"blocks.{i}.attn.v_proj.weight": f"blk.{i}.attn_v.weight",
                f"blocks.{i}.attn.o_proj.weight": f"blk.{i}.attn_output.weight",
                f"blocks.{i}.norm2.weight": f"blk.{i}.ffn_norm.weight",
                f"blocks.{i}.ffn.w_gate.weight": f"blk.{i}.ffn_gate.weight",
                f"blocks.{i}.ffn.w_up.weight": f"blk.{i}.ffn_up.weight",
                f"blocks.{i}.ffn.w_down.weight": f"blk.{i}.ffn_down.weight",
            }
        )
    return m


def export_to_gguf(ckpt_dir: str | Path, out_path: str | Path, outtype: str = "q8_0", model_name: str = "QorGPT-1-Luna") -> Path:
    ckpt_dir = Path(ckpt_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    llama_ftype, target_qtype = FTYPE_MAP[outtype.lower()]
    tok = QorBPE.load(ckpt_dir / "bpe.json")
    pt_file = ckpt_dir / "best_model.pt" if (ckpt_dir / "best_model.pt").is_file() else (ckpt_dir / "model.pt")
    ck = torch.load(pt_file, map_location="cpu", weights_only=False)
    model = QorGPT.from_checkpoint(ck, dropout=0.0).eval()

    arch_str = gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.QWEN3]
    writer = gguf.GGUFWriter(path=None, arch=arch_str)
    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name(model_name)

    head_dim = model.dim // model.n_head
    writer.add_block_count(int(model.n_layer))
    writer.add_context_length(int(model.seq_len))
    writer.add_embedding_length(int(model.dim))
    writer.add_feed_forward_length(int(model.hidden_dim))
    writer.add_head_count(int(model.n_head))
    writer.add_head_count_kv(int(model.n_kv_head))
    writer.add_key_length(int(head_dim))
    writer.add_value_length(int(head_dim))
    writer.add_rope_dimension_count(int(head_dim))
    writer.add_rope_freq_base(float(model.rope_theta))
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_file_type(llama_ftype)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    merge_ranks = {merged: rank for rank, (_pair, merged) in enumerate(tok.merges.items())}
    tokens, scores, toktypes = [], [], []
    for i in range(model.vocab):
        s = tok.vocab[i] if i < len(tok.vocab) else f"<unused_{i}>"
        tokens.append(s)
        if s == "<unk>":
            scores.append(0.0)
            toktypes.append(gguf.TokenType.UNKNOWN)
        elif s in SPECIAL_SET:
            scores.append(0.0)
            toktypes.append(gguf.TokenType.CONTROL)
        elif s.startswith("<unused_") and s.endswith(">"):
            scores.append(-10000.0)
            toktypes.append(gguf.TokenType.UNUSED)
        elif s in merge_ranks:
            scores.append(-float(merge_ranks[s]))
            toktypes.append(gguf.TokenType.NORMAL)
        else:
            scores.append(0.0)
            toktypes.append(gguf.TokenType.NORMAL)

    writer.add_tokenizer_model("llama")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)
    writer.add_unk_token_id(int(tok.unk_id))
    writer.add_pad_token_id(int(tok.pad_id))
    writer.add_bos_token_id(int(tok.bos_id))
    writer.add_eos_token_id(int(tok.eos_id))
    writer.add_eot_token_id(int(tok.eos_id))
    writer.add_add_bos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_chat_template(QORGPT_CHAT_TEMPLATE)

    tmap = _tensor_map(model.n_layer, model.tie_weights)
    for pt_name, tensor in model.state_dict().items():
        if pt_name == "head.weight" and model.tie_weights:
            continue
        if pt_name not in tmap:
            continue
        gguf_name = tmap[pt_name]
        arr = tensor.detach().cpu().to(torch.float32).numpy()
        qtype = gguf.GGMLQuantizationType.F32 if (arr.ndim <= 1 or gguf_name.endswith("_norm.weight")) else target_qtype
        try:
            qdata = gguf.quants.quantize(arr, qtype)
        except Exception:
            qtype = gguf.GGMLQuantizationType.F16
            qdata = gguf.quants.quantize(arr, qtype)
        writer.add_tensor(gguf_name, qdata, raw_dtype=qtype)

    writer.write_header_to_file(path=out_path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    return out_path


def write_modelfile(gguf_filename: str, dest_path: str | Path) -> Path:
    dest_path = Path(dest_path)
    content = f'''FROM ./{gguf_filename}

TEMPLATE """{{{{- range .Messages }}}}{{{{- if eq .Role "system" }}}}<user>Система: {{{{ .Content }}}}
<assistant>Понятно.<eos>
{{{{- else if eq .Role "user" }}}}<user>{{{{ .Content }}}}
<assistant>{{{{- else if eq .Role "assistant" }}}}{{{{ .Content }}}}<eos>
{{{{- end }}}}{{{{- end }}}}"""

PARAMETER temperature 0.65
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER min_p 0.08
PARAMETER repeat_penalty 1.15
PARAMETER stop "<eos>"
PARAMETER stop "<user>"
'''
    dest_path.write_text(content, encoding="utf-8")
    return dest_path


def main():
    ap = argparse.ArgumentParser(description="Экспорт QorGPT (.pt + bpe.json) в GGUF.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--outtype", default="q8_0", choices=sorted(FTYPE_MAP))
    ap.add_argument("--name", default="QorGPT-1-Luna")
    ap.add_argument("--modelfile", action="store_true")
    args = ap.parse_args()

    out = export_to_gguf(args.ckpt, args.out, outtype=args.outtype, model_name=args.name)
    if args.modelfile:
        write_modelfile(out.name, out.parent / "Modelfile")


if __name__ == "__main__":
    main()
