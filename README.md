QorGPT

<p align="center">
  <img src="https://img.shields.io/badge/QorGPT-Open%20Source-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/AI-Language%20Model-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-In%20Development-orange?style=for-the-badge" />
</p><h3 align="center">Building an open-source language model from scratch.</h3><p align="center">
  An independent LLM research project focused on Russian language understanding, coding, and intelligent conversation.
</p><p align="center">
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#training-data">Training Data</a> •
  <a href="#roadmap">Roadmap</a>
</p>---

Overview

QorGPT is an open-source project focused on developing an original, efficient language model from scratch.

The project aims to create a compact yet capable LLM with Russian language support, conversational abilities, code understanding, and text generation.

Unlike projects built on top of existing pretrained models, QorGPT focuses on developing its own architecture, tokenizer, and training pipeline.

Architecture

Parameter| Specification
Architecture| Transformer
Parameters| ~349.5M
Layers| 25
Hidden Size| 1024
Attention Heads| 16
Context Length| 1024
Vocabulary| 16,384
Tokenizer| BPE
Training Target| 7B tokens

Training Data

The planned training corpus consists of:

Dataset| Percentage
FineWeb-2 RU| 69%
Wikipedia| 12%
Wikisource| 10%
Q&A datasets| 7%
Books| 2%

Key Features

- Original Transformer architecture.
- Custom BPE tokenizer.
- Russian-focused pretraining.
- Conversational AI capabilities.
- Code generation and understanding.
- Supervised fine-tuning.
- GGUF and PyTorch model export.

Model Formats

Format| Purpose
".pt"| PyTorch model
".gguf"| Optimized local inference

Roadmap

- [ ] Finalize model architecture.
- [ ] Develop the tokenizer.
- [ ] Prepare the training corpus.
- [ ] Complete pretraining.
- [ ] Implement supervised fine-tuning.
- [ ] Evaluate model performance.
- [ ] Export GGUF and PyTorch weights.
- [ ] Publish model checkpoints.
- [ ] Release inference tools.

Goals

Our long-term goal is to explore how far a relatively compact language model can go through efficient architecture design, high-quality data, and optimized training.

QorGPT aims to make independent LLM research more accessible and contribute to the open-source AI ecosystem.

Contributing

Contributions, suggestions, and research collaboration are welcome.

Feel free to open an issue or submit a pull request.

License

License information will be added when the project license is finalized.

---

<p align="center">
  <b>QorGPT — Built from scratch. Trained with purpose. Open by design.</b>
</p>
