"""Model loading and text generation utilities.

All model loading is done once and cached via @st.cache_resource in the
calling app. This module contains only pure functions.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import pipeline, AutoTokenizer


BASE_MODEL_ID = "gpt2"
FINETUNED_MODEL_ID = "rupeshpanda/gita-text-generation-gpt2"

PROMPT_TEMPLATE = "Q: {question}\nA:"

GENERATION_CONFIG = {
    "max_new_tokens": 150,
    "temperature": 0.7,
    "top_p": 0.9,
    "do_sample": True,
    "repetition_penalty": 1.2,
}

# Terms to highlight in fine-tuned output — Gita-specific vocabulary
GITA_TERMS = {
    "dharma", "karma", "arjuna", "krishna", "atman", "moksha",
    "shloka", "brahman", "yoga", "bhakti", "guna", "sattva",
    "rajas", "tamas", "kurukshetra", "vedas", "upanishads",
    "reincarnation", "liberation", "soul", "self", "duty",
}


def _build_pipeline(model_id: str, device: int = -1):
    """Build a text-generation pipeline for a given model."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    return pipeline(
        "text-generation",
        model=model_id,
        tokenizer=tokenizer,
        device=device,
        pad_token_id=tokenizer.eos_token_id,
    )


def load_models(device: int = -1):
    """Load base and fine-tuned models. Call this once and cache the result."""
    base = _build_pipeline(BASE_MODEL_ID, device)
    finetuned = _build_pipeline(FINETUNED_MODEL_ID, device)
    return base, finetuned


def generate(pipe, question: str) -> dict:
    """
    Run generation for a single question.

    Returns:
        dict with keys: text, tokens, elapsed_seconds
    """
    prompt = PROMPT_TEMPLATE.format(question=question)
    t0 = time.time()
    raw = pipe(prompt, **GENERATION_CONFIG)
    elapsed = round(time.time() - t0, 2)

    full_text = raw[0]["generated_text"]
    # Strip the prompt prefix so we show only the answer
    answer = full_text[len(prompt):].strip()

    # Rough token count from the full output
    token_count = len(full_text.split())

    return {
        "text": answer,
        "tokens": token_count,
        "elapsed_seconds": elapsed,
    }


def generate_parallel(base_pipe, ft_pipe, question: str) -> tuple[dict, dict]:
    """Run both pipelines concurrently and return (base_result, finetuned_result)."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_base = pool.submit(generate, base_pipe, question)
        fut_ft = pool.submit(generate, ft_pipe, question)
        base_result = fut_base.result()
        ft_result = fut_ft.result()
    return base_result, ft_result


def highlight_gita_terms(text: str) -> str:
    """
    Wrap Gita-specific vocabulary in Markdown bold so Streamlit renders them
    highlighted. Case-insensitive match, preserves original casing.
    """
    import re
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(t) for t in GITA_TERMS) + r')\b',
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: f"**{m.group(0)}**", text)
