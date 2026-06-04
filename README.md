# Bhagavad Gita GPT-2 Fine-tuning Demo

A working demonstration of GPT-2 fine-tuning on the Bhagavad Gita text, with a
side-by-side comparison UI showing exactly what fine-tuning changes — and what it doesn't.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rupeshpanda/gita-finetune-demo/blob/main/notebook/gita_finetune.ipynb)
[![HuggingFace Model](https://img.shields.io/badge/🤗%20HuggingFace-rupeshpanda%2Fgita--text--generation--gpt2-orange)](https://huggingface.co/rupeshpanda/gita-text-generation-gpt2)

---

## What this shows

- How to fine-tune a language model on a domain corpus (Bhagavad Gita, Project Gutenberg)
- The visible difference between base GPT-2 and a domain fine-tuned model
- A clear decision framework: when fine-tuning helps vs when RAG is the better call

---

## Try it

| | |
|---|---|
| **Live demo** | _Deploy to Streamlit Cloud — link coming_ |
| **Fine-tuned model** | [rupeshpanda/gita-text-generation-gpt2](https://huggingface.co/rupeshpanda/gita-text-generation-gpt2) |
| **Notebook** | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rupeshpanda/gita-finetune-demo/blob/main/notebook/gita_finetune.ipynb) |
| **EleganceAI explainer** | [eleganceai.ai/lab/gita-finetuning](https://eleganceai.ai/lab/gita-finetuning) |

---

## Run locally

```bash
git clone https://github.com/rupeshpanda/gita-finetune-demo
cd gita-finetune-demo
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Models are loaded from HuggingFace Hub automatically on first run (~1.5 GB total).
Generation runs on CPU by default; change `device=-1` to `device=0` in
`app/utils/inference.py` for GPU.

---

## Repo structure

```
gita-finetune-demo/
├── app/
│   ├── streamlit_app.py        # Main demo UI (side-by-side comparison)
│   ├── pages/
│   │   └── explainer.py        # "What is fine-tuning?" educational sub-page
│   └── utils/
│       └── inference.py        # Model loading and generation logic
├── data/
│   └── fetch_gita.py           # Fetch and pre-process Gita text from Gutenberg
├── notebook/
│   └── gita_finetune.ipynb     # Full training pipeline (run in Google Colab)
├── requirements.txt
└── README.md
```

---

## Stack

| Component | Detail |
|---|---|
| Base model | GPT-2 (124M parameters, OpenAI) |
| Fine-tuning | HuggingFace Transformers `Trainer` |
| Training hardware | Google Colab T4 GPU (~30 min, 3 epochs) |
| Dataset | Bhagavad Gita — Project Gutenberg #2388 |
| UI | Streamlit |
| Model hosting | HuggingFace Hub |

---

## Limitations

GPT-2 is used here for **educational purposes only**.

- Small model (124M) — too small for coherent long-form reasoning
- Trained in 2019 — outdated pretraining data
- No instruction-following alignment (no RLHF)
- Will hallucinate on factual questions

For production Gita Q&A, the right architecture is **RAG over the source text**
(retrieval-augmented generation), not fine-tuning. See the
[explainer page](https://eleganceai.ai/lab/gita-finetuning) for the full decision framework.

---

## Licence

MIT — free to use, adapt, and extend.
