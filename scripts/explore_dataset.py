"""
Section 2.1 — Visual data exploration
=====================================

Produces the two figures required by the assignment brief:

    "Load and display representative sample images and annotate them with
     their location or category, for example library, cafeteria, lecture
     hall.  Plot class distributions such as the number of images per
     building type or area and compare similar versus dissimilar locations."

Outputs:
    docs/figures/class_distribution.png     — bar chart, #images per category
    docs/figures/sample_images.png          — grid of one sample per category
                                              annotated with the category name
    docs/figures/dataset_summary.txt        — plain-text counts for the report

Usage:
    python scripts/explore_dataset.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "data" / "images"
FIGURES_DIR = ROOT / "docs" / "figures"
MANIFEST = IMAGES_DIR / "manifest.json"

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def collect_categories() -> dict[str, list[Path]]:
    """Walk data/images/<category>/ folders and group files by category."""
    out: dict[str, list[Path]] = {}
    for child in sorted(IMAGES_DIR.iterdir()):
        if not child.is_dir():
            continue
        files = sorted(
            p for p in child.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXT
        )
        if files:
            out[child.name] = files
    return out


def plot_class_distribution(
    counts: Counter,
    out_path: Path,
) -> None:
    """Bar chart of #images per category."""
    categories = list(counts.keys())
    values = [counts[c] for c in categories]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(categories, values, color="#2b6cb0", edgecolor="#1a365d")
    ax.set_title(
        "BSBI Berlin campus dataset — images per category",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Knowledge-base category", fontsize=11)
    ax.set_ylabel("Number of images", fontsize=11)
    ax.set_ylim(0, max(values) + 1)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.05,
            str(value),
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_sample_grid(
    grouped: dict[str, list[Path]],
    out_path: Path,
) -> None:
    """Grid showing one sample per category, captioned with the category name."""
    categories = list(grouped.keys())
    n = len(categories)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.6 * rows))
    axes = axes.flatten() if rows * cols > 1 else [axes]

    for ax, category in zip(axes, categories):
        sample = grouped[category][0]
        img = Image.open(sample).convert("RGB")
        ax.imshow(img)
        ax.set_title(
            f"{category}\n{sample.name}",
            fontsize=10, fontweight="bold",
        )
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(
        "Section 2.1 — Representative sample per category "
        "(annotated by knowledge-base category)",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_summary(counts: Counter, total: int, out_path: Path) -> None:
    """Plain-text summary, easy to paste into the report."""
    lines = [
        "Section 2.1 — Visual data summary",
        "=" * 50,
        f"Total images : {total}",
        f"Categories   : {len(counts)}",
        "",
        "Per-category counts:",
    ]
    for category, value in counts.most_common():
        lines.append(f"  {category:<18} {value:>3}")

    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as fh:
            meta = json.load(fh)
        lines.extend([
            "",
            "Manifest-tracked entries:",
            f"  {len(meta.get('items', []))} items recorded "
            f"with source URLs in data/images/manifest.json",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    grouped = collect_categories()
    if not grouped:
        print("No images found under data/images/. Nothing to plot.")
        return 1

    counts = Counter({c: len(files) for c, files in grouped.items()})
    total = sum(counts.values())

    dist_path = FIGURES_DIR / "class_distribution.png"
    samples_path = FIGURES_DIR / "sample_images.png"
    summary_path = FIGURES_DIR / "dataset_summary.txt"

    plot_class_distribution(counts, dist_path)
    plot_sample_grid(grouped, samples_path)
    write_summary(counts, total, summary_path)

    print(f"Wrote: {dist_path.relative_to(ROOT)}")
    print(f"Wrote: {samples_path.relative_to(ROOT)}")
    print(f"Wrote: {summary_path.relative_to(ROOT)}")
    print()
    print(f"Total images: {total}  across {len(counts)} categories")
    for category, value in counts.most_common():
        print(f"  {category:<18} {value:>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
