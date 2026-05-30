"""
Section 4.1 — CLIP+FAISS retrieval demonstration.

Loads the pre-built indexes (see ``scripts/build_clip_index.py``) and runs
three representative queries that exercise every retrieval mode the
chatbot uses at inference time:

    1. image  → KB record   (primary path — "user uploads a photo, system
                              returns the matching campus location")
    2. text   → image       (e.g. "show me the library")
    3. image  → image       (used in the Section 2.1 "similar versus
                              dissimilar locations" comparison)

Outputs:
    docs/figures/clip_retrieval_demo.png
        Visual contact sheet of each query and its top-3 matches with the
        cosine-similarity scores.
    docs/figures/clip_retrieval_summary.txt
        Plain-text version of the same results (paste-into-report friendly).

Usage:
    python scripts/demo_clip_retrieval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.clip_retriever import CLIPRetriever, FAISSIndex   # noqa: E402

MODELS_DIR = ROOT / "models"
FIGURES = ROOT / "docs" / "figures"

# Demo queries — each tuple is (mode, source, description). The source is
# a filesystem path for image queries, or a raw string for text queries.
DEMO_QUERIES: list[tuple[str, str, str]] = [
    ("image_to_kb",
     "data/images/cafeteria/bsbi_cafeteria.jpg",
     "User uploads a photo of the cafeteria"),
    ("image_to_kb",
     "data/images/lecture_hall/alte_post_auditorium.jpg",
     "User uploads a photo of the auditorium"),
    ("text_to_image",
     "the photo studio with backdrop and lights",
     "User asks 'show me the photo studio'"),
    ("image_to_image",
     "data/images/main_building/alte_post_exterior.jpg",
     "Find images most similar to the exterior shot"),
]

TOP_K = 3


def load_query_image(rel_path: str) -> tuple[Image.Image, str]:
    path = ROOT / rel_path
    return Image.open(path).convert("RGB"), path.name


def plot_image_to_kb(
    ax_query, ax_results, query_img: Image.Image, query_label: str,
    matches: list[tuple[float, "FAISSIndex.records[0]"]],   # noqa: F722
) -> None:
    ax_query.imshow(query_img)
    ax_query.set_title(f"Query image\n{query_label}", fontsize=9, fontweight="bold")
    ax_query.axis("off")

    rows = "\n".join(
        f"{i + 1}. {rec.label}\n     "
        f"({rec.extra.get('category', '?')})  cos={score:.3f}"
        for i, (score, rec) in enumerate(matches)
    )
    ax_results.text(0.02, 0.98, rows, va="top", ha="left",
                    family="monospace", fontsize=9, transform=ax_results.transAxes)
    ax_results.set_title("Top-3 KB matches", fontsize=9, fontweight="bold")
    ax_results.axis("off")


def plot_text_to_image(
    axes, query_text: str, matches,
) -> None:
    axes[0].text(
        0.5, 0.5,
        f"\"{query_text}\"",
        ha="center", va="center", wrap=True,
        fontsize=10, fontweight="bold",
        transform=axes[0].transAxes,
    )
    axes[0].set_title("Query text", fontsize=9, fontweight="bold")
    axes[0].axis("off")

    for ax, (score, rec) in zip(axes[1:], matches[:TOP_K]):
        img = Image.open(ROOT / rec.key).convert("RGB")
        ax.imshow(img)
        ax.set_title(
            f"{rec.extra.get('category', '?')}\ncos={score:.3f}",
            fontsize=8,
        )
        ax.axis("off")


def plot_image_to_image(
    axes, query_img: Image.Image, query_label: str, matches,
) -> None:
    axes[0].imshow(query_img)
    axes[0].set_title(f"Query image\n{query_label}", fontsize=9, fontweight="bold")
    axes[0].axis("off")

    for ax, (score, rec) in zip(axes[1:], matches[:TOP_K]):
        img = Image.open(ROOT / rec.key).convert("RGB")
        ax.imshow(img)
        ax.set_title(
            f"{rec.extra.get('category', '?')}\ncos={score:.3f}",
            fontsize=8,
        )
        ax.axis("off")


def main() -> int:
    if not (MODELS_DIR / "kb_text_index").exists():
        print(
            "Indexes not found. Run scripts/build_clip_index.py first.",
            file=sys.stderr,
        )
        return 1

    print("Loading indexes...")
    kb_index = FAISSIndex.load(MODELS_DIR / "kb_text_index")
    image_index = FAISSIndex.load(MODELS_DIR / "campus_image_index")

    print(f"  kb_text_index    : {len(kb_index.records)} vectors")
    print(f"  campus_image_idx : {len(image_index.records)} vectors")

    print("\nLoading CLIP for query encoding...")
    retriever = CLIPRetriever()

    FIGURES.mkdir(parents=True, exist_ok=True)
    n_rows = len(DEMO_QUERIES)
    fig, axes = plt.subplots(n_rows, 1 + TOP_K, figsize=(14, 3.4 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    summary_lines: list[str] = [
        "Section 4.1 — CLIP+FAISS retrieval demo results",
        "=" * 64,
    ]

    for row, (mode, source, label) in enumerate(DEMO_QUERIES):
        summary_lines.append(f"\n[{mode}] {label}")
        if mode == "image_to_kb":
            img, name = load_query_image(source)
            vec = retriever.encode_images([img])
            matches = kb_index.search(vec, k=TOP_K)[0]
            plot_image_to_kb(axes[row, 0], axes[row, 1], img, name, matches)
            for ax in axes[row, 2:]:
                ax.axis("off")
            for score, rec in matches:
                summary_lines.append(
                    f"  cos={score:.3f}  {rec.label} "
                    f"[{rec.extra.get('category')}]"
                )

        elif mode == "text_to_image":
            vec = retriever.encode_texts([source])
            matches = image_index.search(vec, k=TOP_K)[0]
            plot_text_to_image(axes[row], source, matches)
            for score, rec in matches:
                summary_lines.append(
                    f"  cos={score:.3f}  {rec.key} "
                    f"[{rec.extra.get('category')}]"
                )

        elif mode == "image_to_image":
            img, name = load_query_image(source)
            vec = retriever.encode_images([img])
            matches = image_index.search(vec, k=TOP_K + 1)[0]
            # Drop self-match (query is in the index — cos = 1.0)
            matches = [m for m in matches if Path(m[1].key).name != name][:TOP_K]
            plot_image_to_image(axes[row], img, name, matches)
            for score, rec in matches:
                summary_lines.append(
                    f"  cos={score:.3f}  {rec.key} "
                    f"[{rec.extra.get('category')}]"
                )

    fig.suptitle(
        "Section 4.1 — CLIP + FAISS retrieval (zero-shot, "
        "openai/clip-vit-base-patch32)",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig_path = FIGURES / "clip_retrieval_demo.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    summary_path = FIGURES / "clip_retrieval_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"\nWrote {fig_path.relative_to(ROOT)}")
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
