<div align="center">

<img src="assets/logo.svg" width="112" height="112" alt="QorGPT Logo" />

# QorGPT

**Independent Open-Source Language Model Research — Built From Scratch**

Building an original Russian-focused Large Language Model from zero pretrained weights:<br/>
custom Transformer architecture, BPE tokenizer, 7B-token training pipeline, and native `.pt` / `.gguf` inference.

<p>
  <a href="https://github.com/nvmook/QorGPT/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Parameters-349.5M-8B5CF6?style=flat-square" alt="349.5M Parameters" />
  <img src="https://img.shields.io/badge/Target_Corpus-7B_Tokens-6366F1?style=flat-square" alt="7B Tokens" />
  <img src="https://img.shields.io/badge/Context-1024-0EA5E9?style=flat-square" alt="Context 1024" />
  <img src="https://img.shields.io/badge/Formats-.PT_%7C_.GGUF-EE4C2C?style=flat-square" alt="PT and GGUF" />
</p>

<p>
  <a href="#about">About</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#training">Training Pipeline</a> •
  <a href="#formats">Formats</a> •
  <a href="#roadmap">Roadmap</a> •
  <a href="#goals">Goals</a> •
  <a href="#contributing">Contributing</a>
</p>

<p>
  <a href="https://github.com/nvmook/QorGPT/releases"><img src="https://img.shields.io/badge/Download-Releases-8B5CF6?style=for-the-badge&logo=github&logoColor=white" alt="Releases" /></a>
  &nbsp;
  <a href="https://github.com/nvmook/QorGPT/issues"><img src="https://img.shields.io/badge/Report-Issue-1F2937?style=for-the-badge&logo=github&logoColor=white" alt="Issues" /></a>
</p>

</div>

---

<a id="about"></a>

## ◈ About the Project

**QorGPT** is an independent open-source AI research initiative focused on designing and training an original Large Language Model (**LLM**) completely from scratch.

The project explores compute-efficient language modeling with a primary focus on **Russian language understanding**, **code generation**, **structured reasoning**, and **natural conversational AI**.

> [!NOTE]
> Unlike fine-tunes built on top of existing third-party checkpoints, **QorGPT** develops its own model graph, custom `16,384`-token BPE vocabulary, data curation pipeline, and export tooling from the ground up.

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>◉ Core Research</h4>
      <ul>
        <li>Custom decoder-only Transformer architecture</li>
        <li>Dedicated Russian + code BPE tokenizer</li>
        <li>Compute-efficient 7B-token pretraining</li>
        <li>Supervised fine-tuning (SFT) &amp; alignment</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>◉ Target Capabilities</h4>
      <ul>
        <li>Fluent Russian text understanding &amp; generation</li>
        <li>Multi-turn conversational dialogue</li>
        <li>Programming &amp; code synthesis</li>
        <li>Portable local inference (<code>.pt</code> &amp; <code>.gguf</code>)</li>
      </ul>
    </td>
  </tr>
</table>

---

<a id="architecture"></a>

## ◈ Model Architecture

<div align="center">

| Specification | Configuration |
| :--- | :--- |
| **Architecture** | Decoder-only Transformer |
| **Parameters** | `349.5M` |
| **Layers** | `25` |
| **Hidden Dimension** | `1,024` |
| **Attention Heads** | `16` |
| **Context Length** | `1,024` tokens |
| **Vocabulary Size** | `16,384` tokens |
| **Tokenizer** | Custom Byte-Pair Encoding (`BPE`) |
| **Pretraining Target** | `7B` tokens |

</div>

---

<a id="training"></a>

## ◈ Training Pipeline

### End-to-End Workflow

```mermaid
flowchart LR
    A["Raw Corpora (RU + Code)"] --> B["Filtering & Dedup"]
    B --> C["Custom BPE (16,384)"]
    C --> D["Pretraining (349.5M / 7B tok)"]
    D --> E["Supervised Fine-Tuning"]
    E --> F["PyTorch (.pt) & GGUF (.gguf)"]
```

### Planned Pretraining Corpus Composition (`7B` Tokens)

| Data Source | Domain | Distribution | Share |
| :--- | :--- | :--- | ---: |
| **FineWeb-2 RU** | Filtered Russian web prose | `██████████████░░░░░░` | **69%** |
| **Wikipedia RU** | Encyclopedic knowledge | `███░░░░░░░░░░░░░░░░░` | **12%** |
| **Wikisource RU** | Classical literature &amp; texts | `██░░░░░░░░░░░░░░░░░░` | **10%** |
| **Q&amp;A Datasets** | Structured instructions &amp; dialogue | `█░░░░░░░░░░░░░░░░░░░` | **7%** |
| **Books** | Long-form narrative prose | `░░░░░░░░░░░░░░░░░░░░` | **2%** |

### Pipeline Stages

1. **Dataset Collection &amp; Preprocessing** — streaming acquisition, quality filtering, and deduplication.
2. **Tokenizer Training** — building a lossless `16,384`-token BPE vocabulary tailored to Cyrillic and code.
3. **Model Initialization** — configuring the 25-layer, 1024-dim (`349.5M`) Transformer graph.
4. **Large-Scale Pretraining** — autoregressive language modeling across the `7B`-token target mix.
5. **Supervised Fine-Tuning (SFT)** — instruction following, multi-turn dialogue, and coding tasks.
6. **Evaluation &amp; Export** — benchmarking generalization and packaging quantized `.gguf` / `.pt` artifacts.

---

<a id="formats"></a>

## ◈ Technology &amp; Formats

<table>
  <tr>
    <td align="center" width="50%" valign="top">
      <h4>PyTorch Checkpoints</h4>
      <p>
        <img src="https://img.shields.io/badge/.PT-Training_%26_Research-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
      </p>
      <p>Native architecture research, pretraining, fine-tuning, and evaluation.</p>
    </td>
    <td align="center" width="50%" valign="top">
      <h4>GGUF Quantized Weights</h4>
      <p>
        <img src="https://img.shields.io/badge/.GGUF-Local_Inference-8B5CF6?style=for-the-badge" alt="GGUF" />
      </p>
      <p>Fast CPU / GPU / mobile inference in <code>llama.cpp</code>, Ollama, LM Studio, and PocketPal AI.</p>
    </td>
  </tr>
</table>

---

<a id="roadmap"></a>

## ◈ Development Roadmap

| Stage | Milestone | Status |
| :---: | :--- | :---: |
| `01` | Transformer architecture design (`349.5M`) | 🗓️ Planned |
| `02` | Custom `16,384` BPE tokenizer | 🗓️ Planned |
| `03` | `7B`-token dataset curation &amp; preprocessing | 🗓️ Planned |
| `04` | Base model pretraining | 🗓️ Planned |
| `05` | Supervised fine-tuning (dialogue &amp; code) | 🗓️ Planned |
| `06` | Benchmark &amp; quality evaluation | 🗓️ Planned |
| `07` | Public PyTorch (`.pt`) &amp; `.gguf` release | 🗓️ Planned |

---

<a id="goals"></a>

## ◈ Project Goals

- **Independence** — train an original language model from scratch without relying on existing pretrained weights.
- **Efficiency** — maximize linguistic and coding quality per parameter on accessible hardware.
- **Accessibility** — ship compact weights ready for local desktops, laptops, and mobile devices via GGUF.
- **Transparency** — document architecture choices, data composition, training scripts, and evaluation results openly.
- **Innovation** — explore modern architectural improvements in sub-500M Russian language models.

---

<a id="contributing"></a>

## ◈ Contributing

Contributions, ideas, and research discussions are welcome! Whether your focus is model architecture, data engineering, tokenization, or inference optimization:

1. Open an [Issue](https://github.com/nvmook/QorGPT/issues) to discuss bugs, ideas, or architectural proposals.
2. Submit a [Pull Request](https://github.com/nvmook/QorGPT/pulls) with clear descriptions and reproducible changes.
3. Share benchmark insights and training experiments.

---

<a id="license"></a>

## ◈ License

**QorGPT** is released under the **MIT License**. See [LICENSE](LICENSE) for full license text.

---

<div align="center">

**QorGPT** — *Built from scratch. Trained with purpose. Open by design.*

<p>
  <a href="https://github.com/nvmook/QorGPT"><img src="https://img.shields.io/badge/GitHub-nvmook%2FQorGPT-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repo" /></a>
</p>

<sub>Independent Open-Source AI Research Project · © 2026 nvmook</sub>

</div>
