"""
Section 2.2 — Text and audio data exploration.

Assignment requirement:
    "Transcribe audio files, tokenize and explore text queries, and analyse
     vocabulary and intent categories."

This script produces the following figures and summary outputs (Whisper
transcription itself happens later in Section 4.2):

    docs/figures/intent_distribution.png
        Bar chart of #queries per intent (text corpus).

    docs/figures/phrasing_style_distribution.png
        Stacked bar chart of phrasing styles (formal/casual/abbreviated) per
        intent — supports the linguistic-diversity bias dimension in Sec 7.

    docs/figures/query_length_by_intent.png
        Box plot of word counts per intent — informs DistilBERT max-length
        choice in Section 3.3 (text preprocessing).

    docs/figures/top_vocabulary.png
        Top-25 vocabulary terms (stop-word filtered) — vocabulary coverage
        signal.

    docs/figures/audio_accent_distribution.png
        Bar chart of accents in the synthetic voice subset.

    docs/figures/text_audio_summary.txt
        Plain-text summary table (paste-into-report friendly).

Usage:
    python scripts/explore_text_audio.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEXT_PATH = ROOT / "data" / "text" / "faq_corpus.json"
AUDIO_MANIFEST = ROOT / "data" / "audio" / "manifest.json"
FIGURES_DIR = ROOT / "docs" / "figures"

# Common English stop-words — short list, enough for vocab analysis here.
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "about",
    "and", "or", "but", "if", "as", "it", "this", "that", "these", "those",
    "i", "me", "my", "you", "your", "we", "our", "do", "does", "did", "have",
    "has", "had", "can", "could", "would", "should", "will", "shall", "may",
    "what", "where", "when", "who", "how", "which", "whose", "why",
    "there", "any", "some", "all", "no", "not",
}

TOKEN_RE = re.compile(r"\b[a-z][a-z0-9'&]*\b")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def plot_intent_distribution(queries: list[dict], out_path: Path) -> Counter:
    intents = [q["intent"] for q in queries]
    counts = Counter(intents)
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    labels, values = zip(*ordered)

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bars = ax.bar(labels, values, color="#2b6cb0", edgecolor="#1a365d")
    ax.set_title("Text corpus — queries per intent", fontsize=13, fontweight="bold")
    ax.set_xlabel("Intent")
    ax.set_ylabel("Number of queries")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, str(v),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return counts


def plot_phrasing_style(queries: list[dict], out_path: Path) -> None:
    """Stacked bar: phrasing styles per intent."""
    style_set = sorted({q["phrasing_style"] for q in queries})
    intents = sorted({q["intent"] for q in queries})
    matrix: dict[str, dict[str, int]] = {i: {s: 0 for s in style_set} for i in intents}
    for q in queries:
        matrix[q["intent"]][q["phrasing_style"]] += 1

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bottoms = np.zeros(len(intents))
    palette = {"formal": "#2b6cb0", "casual": "#38a169", "abbreviated": "#dd6b20"}
    for style in style_set:
        values = [matrix[i][style] for i in intents]
        ax.bar(intents, values, bottom=bottoms,
               label=style, color=palette.get(style, "#888"))
        bottoms += values

    ax.set_title("Phrasing-style mix per intent (linguistic diversity)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Intent")
    ax.set_ylabel("Number of queries")
    ax.legend(title="phrasing_style", loc="upper right", frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_query_length(queries: list[dict], out_path: Path) -> dict[str, dict]:
    intents = sorted({q["intent"] for q in queries})
    by_intent = {i: [] for i in intents}
    for q in queries:
        by_intent[q["intent"]].append(len(tokenize(q["text"])))

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    data = [by_intent[i] for i in intents]
    bp = ax.boxplot(
        data, labels=intents, patch_artist=True, showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "#dd6b20",
                   "markeredgecolor": "black", "markersize": 6},
    )
    for patch in bp["boxes"]:
        patch.set(facecolor="#bee3f8", edgecolor="#2c5282")
    ax.set_title("Query length (tokens) per intent",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Intent")
    ax.set_ylabel("Number of tokens")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        i: {"min": min(v), "max": max(v),
            "mean": round(sum(v) / len(v), 2), "n": len(v)}
        for i, v in by_intent.items()
    }


def plot_top_vocab(queries: list[dict], out_path: Path, top_n: int = 25) -> dict:
    counter: Counter[str] = Counter()
    for q in queries:
        for tok in tokenize(q["text"]):
            if tok in STOP_WORDS:
                continue
            counter[tok] += 1

    top = counter.most_common(top_n)
    labels, values = zip(*top)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(labels[::-1], values[::-1], color="#319795", edgecolor="#234e52")
    ax.set_title(f"Top-{top_n} vocabulary (stop-words filtered)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Frequency")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "total_tokens": sum(counter.values()),
        "unique_tokens": len(counter),
        "top": top,
    }


def plot_accent_distribution(audio_entries: list[dict], out_path: Path) -> Counter:
    counts = Counter(e["accent"] for e in audio_entries)
    ordered = sorted(counts.items())
    labels, values = zip(*ordered)
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bars = ax.bar(labels, values, color="#805ad5", edgecolor="#44337a")
    ax.set_title("Synthetic voice subset — accents represented",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Accent (gTTS tld parameter)")
    ax.set_ylabel("Number of clips")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1, str(v),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return counts


def write_summary(
    intent_counts: Counter, length_stats: dict, vocab: dict,
    accent_counts: Counter, n_queries: int, n_audio: int,
    out_path: Path,
) -> None:
    lines = [
        "Section 2.2 — Text & audio data summary",
        "=" * 60,
        f"Text corpus    : {n_queries} queries",
        f"Voice clips    : {n_audio} mp3 files",
        f"Unique tokens  : {vocab['unique_tokens']}",
        f"Total tokens   : {vocab['total_tokens']}",
        "",
        "Intent counts:",
    ]
    for intent, n in intent_counts.most_common():
        lines.append(f"  {intent:<18} {n:>4}")
    lines.append("")
    lines.append("Query length (tokens) per intent:")
    for intent, s in length_stats.items():
        lines.append(
            f"  {intent:<18} n={s['n']:>3}  min={s['min']:>2}  "
            f"mean={s['mean']:>5}  max={s['max']:>2}"
        )
    lines.append("")
    lines.append("Accent distribution (voice subset):")
    for accent, n in accent_counts.most_common():
        lines.append(f"  {accent:<24} {n:>3}")
    lines.append("")
    lines.append("Top-15 vocabulary terms:")
    for tok, n in vocab["top"][:15]:
        lines.append(f"  {tok:<22} {n:>4}")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with TEXT_PATH.open(encoding="utf-8") as fh:
        corpus = json.load(fh)
    with AUDIO_MANIFEST.open(encoding="utf-8") as fh:
        audio_manifest = json.load(fh)

    queries = corpus["queries"]
    audio_entries = audio_manifest["entries"]

    intent_counts = plot_intent_distribution(
        queries, FIGURES_DIR / "intent_distribution.png"
    )
    plot_phrasing_style(queries, FIGURES_DIR / "phrasing_style_distribution.png")
    length_stats = plot_query_length(
        queries, FIGURES_DIR / "query_length_by_intent.png"
    )
    vocab = plot_top_vocab(queries, FIGURES_DIR / "top_vocabulary.png")
    accent_counts = plot_accent_distribution(
        audio_entries, FIGURES_DIR / "audio_accent_distribution.png"
    )

    write_summary(
        intent_counts, length_stats, vocab, accent_counts,
        len(queries), len(audio_entries),
        FIGURES_DIR / "text_audio_summary.txt",
    )

    for name in ("intent_distribution", "phrasing_style_distribution",
                 "query_length_by_intent", "top_vocabulary",
                 "audio_accent_distribution"):
        print(f"Wrote: {(FIGURES_DIR / (name + '.png')).relative_to(ROOT)}")
    print(f"Wrote: {(FIGURES_DIR / 'text_audio_summary.txt').relative_to(ROOT)}")
    print(f"\nText queries : {len(queries)}")
    print(f"Voice clips  : {len(audio_entries)}")
    print(f"Unique vocab : {vocab['unique_tokens']} tokens "
          f"(total {vocab['total_tokens']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
