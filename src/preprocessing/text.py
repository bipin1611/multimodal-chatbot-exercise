"""
Section 3.3 — Text preprocessing pipeline.

Implements the steps mandated by the assignment brief:
    "Lowercase the text, remove stop words and apply tokenization.
     Perform train and validation splits.
     Consider advanced techniques such as stemming or lemmatization if
     beneficial."

The DistilBERT classifier in Section 4.2 uses its own sub-word tokenizer at
training time. This module produces the *classical* tokenized representation
required by the brief and the train/validation split that downstream code
will consume.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import train_test_split

# A short, project-scoped stop-word list. Avoids an NLTK dependency.
STOP_WORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "about",
    "and", "or", "but", "if", "as", "it", "this", "that", "these", "those",
    "i", "me", "my", "you", "your", "we", "our", "do", "does", "did",
    "have", "has", "had", "can", "could", "would", "should", "will", "shall",
    "may", "there", "any", "some", "all", "no", "not",
})

TOKEN_RE = re.compile(r"\b[a-z][a-z0-9'&]*\b")


def clean(text: str) -> str:
    """Lowercase and collapse whitespace. Keeps punctuation since tokenize()
    will discard it via regex."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> list[str]:
    """Regex tokenization. Lowercases via clean() implicitly when called
    after it; otherwise applies its own pattern that already requires
    lowercase letters."""
    return TOKEN_RE.findall(text.lower())


def remove_stop_words(tokens: Iterable[str]) -> list[str]:
    return [t for t in tokens if t not in STOP_WORDS]


# Tiny Porter-style stemmer covering only the suffixes that appear in this
# corpus. Replace with nltk.stem.SnowballStemmer if a heavier dependency is
# acceptable later. Kept as an *optional* step per the brief.
_SUFFIX_RULES = [
    ("ies", "y"),
    ("ing", ""),
    ("ed", ""),
    ("ly", ""),
    ("es", ""),
    ("s", ""),
]


def simple_stem(token: str) -> str:
    if len(token) <= 3:
        return token
    for suffix, replacement in _SUFFIX_RULES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


@dataclass(frozen=True)
class PreprocessedQuery:
    id: str
    text: str
    cleaned: str
    tokens: list[str]
    tokens_no_stop: list[str]
    stems: list[str]
    intent: str
    target_location: str | None


def preprocess_query(query: dict, stem: bool = False) -> PreprocessedQuery:
    cleaned = clean(query["text"])
    tokens = tokenize(cleaned)
    tokens_no_stop = remove_stop_words(tokens)
    stems = [simple_stem(t) for t in tokens_no_stop] if stem else tokens_no_stop
    return PreprocessedQuery(
        id=query["id"],
        text=query["text"],
        cleaned=cleaned,
        tokens=tokens,
        tokens_no_stop=tokens_no_stop,
        stems=stems,
        intent=query["intent"],
        target_location=query.get("target_location"),
    )


def stratified_split(
    queries: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Stratified train/val split by intent label."""
    labels = [q["intent"] for q in queries]
    train, val = train_test_split(
        queries,
        test_size=val_ratio,
        stratify=labels,
        random_state=seed,
    )
    return list(train), list(val)


def load_corpus(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)["queries"]
