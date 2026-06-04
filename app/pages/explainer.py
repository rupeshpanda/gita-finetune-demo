"""Explainer — "What is Fine-tuning?" educational page."""

import streamlit as st

st.set_page_config(
    page_title="Fine-tuning vs RAG — Full Explainer",
    page_icon="📖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .section-title { font-size: 1.4rem; font-weight: 700; margin-top: 2rem; }
    .callout {
        border-left: 4px solid #C8922A;
        background: #fffbf2;
        padding: 0.8rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
    th { background: #f5f5f5; padding: 0.5rem 0.8rem; text-align: left; font-size: 0.85rem; }
    td { padding: 0.5rem 0.8rem; border-top: 1px solid #eee; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Back link ──────────────────────────────────────────────────────────────────
st.markdown("[← Back to demo](../streamlit_app)")
st.markdown("---")

# ── Title ──────────────────────────────────────────────────────────────────────
st.title("📖 Fine-tuning, RAG, and Why the Difference Matters")
st.markdown(
    "A plain-English guide — written for enterprise practitioners who need to "
    "make the right architectural call, not pass a machine-learning exam."
)
st.markdown("---")

# ── Section 1: What is Fine-tuning? ───────────────────────────────────────────
st.markdown('<p class="section-title">1 — What Is Fine-tuning?</p>', unsafe_allow_html=True)

st.markdown(
    """
Fine-tuning is the process of continuing a model's training on a new, smaller, domain-specific
dataset after it has already been pre-trained on a large general corpus.

The model architecture does **not** change. What changes are the **weights** — the billions of
numerical parameters that encode what the model "knows". Fine-tuning nudges those weights toward
patterns in your new data.

**The analogy:** A generalist doctor completes a 3-month cardiology fellowship.
Their entire medical education is unchanged. But their responses on cardiac questions
become sharper, more precise, and use the right vocabulary.
    """
)

st.markdown(
    '<div class="callout">Fine-tuning adjusts <strong>how the model speaks</strong>. '
    'It does not inject new factual knowledge the way RAG does.</div>',
    unsafe_allow_html=True,
)

with st.expander("What actually changes in the model?"):
    st.markdown(
        """
        During fine-tuning on the Bhagavad Gita:

        - The model saw thousands of `Q: ... A: ...` pairs built from Gita text.
        - Backpropagation updated the attention weights and feed-forward layer weights.
        - The result: when given a Gita-style prompt, the model generates Gita-style output.

        The **vocabulary is unchanged** (same tokenizer, same token IDs). What changes is the
        probability distribution over those tokens given a particular context. Words like
        *dharma*, *karma*, *atman* become more likely; generic internet filler becomes less likely.
        """
    )

# ── Section 2: Why GPT-2 Is Not Ideal ─────────────────────────────────────────
st.markdown('<p class="section-title">2 — Why GPT-2 Is Honest About Its Limits</p>', unsafe_allow_html=True)

st.markdown(
    "GPT-2 is used here for demonstration purposes only. Here is why it has fundamental limits:"
)

st.markdown(
    """
| Limitation | Detail |
|---|---|
| **Size** | 124M parameters — too small for coherent long-form reasoning |
| **Age** | Trained in 2019 — outdated pretraining data |
| **Architecture** | Completion model, not instruction-following |
| **No RLHF** | No alignment training — outputs can be incoherent or drift |
| **Better options** | TinyLlama-1.1B, Mistral-7B, Phi-3 for real use cases |
    """
)

st.markdown(
    '<div class="callout">We used GPT-2 because it is free, trains in ~30 minutes on a Colab T4, '
    'and is sufficient to demonstrate the concept visually. For production, '
    'use an instruction-tuned model with at least 1B parameters.</div>',
    unsafe_allow_html=True,
)

# ── Section 3: Fine-tuning vs RAG ──────────────────────────────────────────────
st.markdown('<p class="section-title">3 — Fine-tuning vs RAG</p>', unsafe_allow_html=True)

st.markdown(
    """
| Dimension | Fine-tuning | RAG |
|---|---|---|
| **What it teaches** | Style and tone | Nothing — retrieves facts |
| **Factual accuracy** | Can hallucinate | Grounded in source text |
| **Source citations** | No | Yes |
| **Cost** | One-time training cost | Inference + vector DB cost |
| **Data updates** | Requires retraining | Update the index |
| **Latency** | Fast (no retrieval step) | Adds retrieval overhead |
| **Best for** | Style transfer, format enforcement | Q&A, fact lookup, live data |
    """
)

st.markdown("")
st.markdown("**Decision framework — which should you use?**")

st.code(
    """
Do you need factual accuracy from a specific document?
├── YES → Use RAG
└── NO  → Do you need a specific output style or format?
           ├── YES → Use Fine-tuning
           └── NO  → Use prompting alone (system prompt engineering)
    """,
    language="text",
)

# ── Section 4: When Fine-tuning IS Right ──────────────────────────────────────
st.markdown('<p class="section-title">4 — When Fine-tuning Is the Right Choice</p>', unsafe_allow_html=True)

st.markdown(
    "There are genuine enterprise use cases where fine-tuning wins over RAG:"
)

cases = [
    (
        "📋 Format enforcement",
        "SAP change request outputs must follow a specific XML or JSON schema. "
        "Fine-tuning on examples teaches the model that schema. RAG cannot enforce format — "
        "it retrieves passages, it doesn't shape structure.",
    ),
    (
        "✍️ Style transfer",
        "Legal contracts written in your firm's specific voice and clause ordering. "
        "A fine-tuned model internalises that style. Prompting alone gives inconsistent results at scale.",
    ),
    (
        "⚡ Latency-critical tasks",
        "No retrieval overhead. A fine-tuned model responds in one forward pass. "
        "When milliseconds matter (embedded apps, mobile), this is decisive.",
    ),
    (
        "🔒 Proprietary task types",
        "Internal framework code review where there is no public documentation to retrieve from. "
        "The training data IS the knowledge — fine-tuning is the only option.",
    ),
    (
        "🏥 Domain vocabulary",
        "Medical, legal, or financial terminology where the base model generates plausible "
        "but wrong jargon. Fine-tuning on validated domain text grounds the vocabulary.",
    ),
]

for icon_title, detail in cases:
    st.markdown(f"**{icon_title}**")
    st.markdown(detail)
    st.markdown("")

# ── Section 5: The Architecture That Works Best ────────────────────────────────
st.markdown('<p class="section-title">5 — The Architecture That Actually Works</p>', unsafe_allow_html=True)

st.markdown(
    """
Neither fine-tuning nor RAG alone is sufficient for enterprise Q&A on a document corpus.
The pattern that works is both together:
    """
)

st.code(
    """
User question
     │
     ▼
 RAG layer          → retrieves the right passage / verse for the question
     │
     ▼
 Fine-tuned model   → formats and explains it in a specific voice and schema
     │
     ▼
 Structured output  → cited, formatted, on-brand
    """,
    language="text",
)

st.markdown(
    """
**RAG handles WHAT to say.** It grounds the answer in your source document, eliminates
hallucination on facts, and provides citations.

**Fine-tuning handles HOW to say it.** It enforces output format, domain tone, and structural
consistency across every response.

This is the context gap thesis made concrete: a model without the right context will hallucinate
facts; a model without the right training will give you the right facts in the wrong shape.
    """
)

st.markdown(
    '<div class="callout">The demo on the main page shows only the fine-tuning half of this picture. '
    'A full production system adds a retrieval layer in front.</div>',
    unsafe_allow_html=True,
)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "Built by [Rupesh Panda](https://linkedin.com/in/rupeshpanda) · "
    "[GitHub](https://github.com/rupeshpanda/gita-finetune-demo) · "
    "[HuggingFace Model](https://huggingface.co/rupeshpanda/gita-text-generation-gpt2) · "
    "[EleganceAI.ai](https://eleganceai.ai)"
)
