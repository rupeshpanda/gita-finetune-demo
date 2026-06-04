"""Fetch and pre-process the Bhagavad Gita text from Project Gutenberg.

Gutenberg #2388 — "The Bhagavad Gita" (Sir Edwin Arnold translation).

Usage:
    python data/fetch_gita.py

Outputs:
    data/gita_raw.txt       — raw downloaded text
    data/train.txt          — 80% training split (100 words/line)
    data/val.txt            — 20% validation split
"""

import re
import urllib.request
from pathlib import Path

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/2388/pg2388.txt"
DATA_DIR = Path(__file__).parent
RAW_PATH = DATA_DIR / "gita_raw.txt"
TRAIN_PATH = DATA_DIR / "train.txt"
VAL_PATH = DATA_DIR / "val.txt"

START_MARKER = "THE BHAGAVAD-GITA"
END_MARKER = "End of the Project Gutenberg"


def fetch_raw() -> str:
    print(f"Downloading from {GUTENBERG_URL} …")
    with urllib.request.urlopen(GUTENBERG_URL) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    RAW_PATH.write_text(raw, encoding="utf-8")
    print(f"Saved raw text → {RAW_PATH}")
    return raw


def clean(text: str) -> str:
    # Trim to actual content
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start != -1:
        text = text[start:end if end != -1 else len(text)]

    # Normalise whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def chunk_by_words(text: str, words_per_line: int = 100) -> str:
    """Flatten to words then re-chunk into fixed-size lines for training."""
    all_words = text.split()
    lines = []
    for i in range(0, len(all_words), words_per_line):
        lines.append(" ".join(all_words[i : i + words_per_line]))
    return "\n".join(lines)


def split_and_save(text: str, train_fraction: float = 0.8) -> None:
    split = int(len(text) * train_fraction)
    TRAIN_PATH.write_text(text[:split], encoding="utf-8")
    VAL_PATH.write_text(text[split:], encoding="utf-8")
    print(f"Train → {TRAIN_PATH}  ({split} chars)")
    print(f"Val   → {VAL_PATH}   ({len(text) - split} chars)")


def main() -> None:
    raw = fetch_raw()
    cleaned = clean(raw)
    chunked = chunk_by_words(cleaned)
    split_and_save(chunked)
    print("Done.")


if __name__ == "__main__":
    main()
