"""Bhagavad Gita Fine-tuning Demo — main Streamlit app.

Side-by-side comparison of base GPT-2 vs Gita fine-tuned GPT-2.
Run with: streamlit run app/streamlit_app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from utils.inference import load_models, generate_parallel, highlight_gita_terms

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Does Fine-tuning Actually Work? | Bhagavad Gita GPT-2 Demo",
    page_icon="🕉️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Saffron accent on pill buttons */
    .stButton > button {
        border-radius: 20px;
        border: 1px solid #C8922A;
        color: #C8922A;
        background: transparent;
        font-size: 0.85rem;
        padding: 0.3rem 0.9rem;
        transition: all 0.2s;
    }
    .stButton > button:hover,
    .stButton > button:focus {
        background: #C8922A;
        color: white;
    }
    .model-label {
        font-weight: 600;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #888;
        margin-bottom: 0.25rem;
    }
    .response-box {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        min-height: 140px;
        background: #fafafa;
        font-size: 0.95rem;
        line-height: 1.65;
    }
    .meta-tag {
        font-size: 0.75rem;
        color: #aaa;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Preset questions ───────────────────────────────────────────────────────────
PRESET_QUESTIONS = [
    "What is the nature of the soul?",
    "How should one perform their duty without attachment?",
    "What is the path to inner peace?",
    "What did Krishna teach Arjuna about fear?",
    "What is karma and how does it work?",
    "How does one attain liberation?",
    "What is the relationship between action and result?",
    "What is the highest form of devotion?",
]

# ── Session state ──────────────────────────────────────────────────────────────
if "selected_question" not in st.session_state:
    st.session_state.selected_question = PRESET_QUESTIONS[0]
if "base_result" not in st.session_state:
    st.session_state.base_result = None
if "ft_result" not in st.session_state:
    st.session_state.ft_result = None
if "generated_for" not in st.session_state:
    st.session_state.generated_for = None

# ── Model loading (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models from HuggingFace… (first run only)")
def get_models():
    return load_models(device=-1)  # switch to device=0 for GPU

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("Does Fine-tuning Actually Work?")
st.markdown(
    "Ask the same question to **base GPT-2** and a **Gita fine-tuned model**. "
    "See what changes — and what doesn't."
)
st.markdown("---")

# ── Question selector (pill buttons) ──────────────────────────────────────────
st.markdown("**Choose a question:**")

cols = st.columns(4)
for i, q in enumerate(PRESET_QUESTIONS):
    col = cols[i % 4]
    label = q if len(q) <= 42 else q[:39] + "…"
    if col.button(label, key=f"q_{i}"):
        st.session_state.selected_question = q
        st.session_state.base_result = None
        st.session_state.ft_result = None
        st.session_state.generated_for = None

st.markdown(f"**Selected:** _{st.session_state.selected_question}_")
st.markdown("")

# ── Generate button ────────────────────────────────────────────────────────────
generate_clicked = st.button("⚡ Generate responses", type="primary")

if generate_clicked:
    with st.spinner("Asking both models… (this takes ~15–30 s on CPU)"):
        base_pipe, ft_pipe = get_models()
        base_res, ft_res = generate_parallel(
            base_pipe, ft_pipe, st.session_state.selected_question
        )
    st.session_state.base_result = base_res
    st.session_state.ft_result = ft_res
    st.session_state.generated_for = st.session_state.selected_question

# ── Two-column output ──────────────────────────────────────────────────────────
if st.session_state.base_result and st.session_state.ft_result:
    st.markdown("---")
    st.markdown(f"**Question:** _{st.session_state.generated_for}_")
    st.markdown("")

    left, right = st.columns(2)

    with left:
        st.markdown('<p class="model-label">🔵 Base GPT-2 (gpt2)</p>', unsafe_allow_html=True)
        base_text = st.session_state.base_result["text"] or "*(no output)*"
        st.markdown(
            f'<div class="response-box">{base_text}</div>',
            unsafe_allow_html=True,
        )
        b = st.session_state.base_result
        st.markdown(
            f'<p class="meta-tag">~{b["tokens"]} tokens · {b["elapsed_seconds"]}s</p>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            '<p class="model-label">🟠 Gita GPT-2 (fine-tuned)</p>',
            unsafe_allow_html=True,
        )
        ft_raw = st.session_state.ft_result["text"] or "*(no output)*"
        ft_highlighted = highlight_gita_terms(ft_raw)
        st.markdown(
            f'<div class="response-box">{ft_highlighted}</div>',
            unsafe_allow_html=True,
        )
        f = st.session_state.ft_result
        st.markdown(
            f'<p class="meta-tag">~{f["tokens"]} tokens · {f["elapsed_seconds"]}s '
            f"· <strong>bold</strong> = Gita vocabulary</p>",
            unsafe_allow_html=True,
        )

# ── Inline explainer (expander) ────────────────────────────────────────────────
st.markdown("---")
with st.expander("What am I seeing here?"):
    st.markdown(
        """
**Base GPT-2** was trained on general internet text scraped before 2019.
It has no knowledge of the Bhagavad Gita. Its responses are generic completions that drift off-topic quickly.

**Gita GPT-2** is the same 124M-parameter model, fine-tuned for 3 epochs on the full text of the
Bhagavad Gita (Project Gutenberg edition). Fine-tuning adjusts the model weights so output reflects
the vocabulary, tone, and themes of that specific corpus.

**What fine-tuning changes:** style, vocabulary, domain tone.

**What fine-tuning does NOT do:** guarantee factual accuracy or real understanding.

*→ Read the full explainer (open the "Explainer" page from the sidebar) to understand when
fine-tuning helps and when RAG is a better choice.*
        """
    )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "Built by [Rupesh Panda](https://linkedin.com/in/rupeshpanda) · "
    "[GitHub](https://github.com/rupeshpanda/gita-finetune-demo) · "
    "[HuggingFace Model](https://huggingface.co/rupeshpanda/gita-text-generation-gpt2) · "
    "[EleganceAI.ai](https://eleganceai.ai)"
)
