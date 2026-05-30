"""
Section 5 — Consolidated evaluation harness.

Produces the four assessment metrics the brief explicitly requires:

    "Retrieval accuracy (top-1 and top-3) for the CLIP vision pipeline;
     intent classification accuracy, precision, recall, and F1 for the
     DistilBERT model; a single baseline Word Error Rate measurement for
     Whisper to characterise transcription quality (note: this is a
     reporting metric, not a training target); and end-to-end knowledge
     base retrieval accuracy for the fused system."

Plus a per-accent WER breakdown that feeds directly into the Section 7
ethics analysis ("Whisper's Word Error Rate varies across accents").

Outputs:
    docs/figures/evaluation_summary.txt
        One table summarising every metric (paste-into-report friendly).

    docs/figures/evaluation_summary.png
        Per-component bar chart of headline metrics.

    docs/figures/wer_by_accent.png
        Six-accent WER bar chart (for the ethics/bias discussion).

    docs/figures/clip_retrieval_per_category.png
        Category-level CLIP retrieval accuracy (top-1 / top-3).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from jiwer import wer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.clip_retriever import CLIPRetriever, FAISSIndex   # noqa: E402
from src.models.fusion import (                                   # noqa: E402
    FusionCheckpoint, TextEmbedder, build_joint_input,
)
from src.models.intent_classifier import IntentClassifier, INTENTS, LABEL2ID   # noqa: E402
from src.models.whisper_asr import WhisperASR                     # noqa: E402
from src.preprocessing.text import load_corpus, stratified_split   # noqa: E402

# -- paths --------------------------------------------------------------------
KB_PATH = ROOT / "data" / "knowledge_base.json"
AUDIO_MANIFEST = ROOT / "data" / "audio" / "manifest.json"
TEXT_CORPUS = ROOT / "data" / "text" / "faq_corpus.json"
IMG_INDEX_DIR = ROOT / "models" / "campus_image_index"
KB_INDEX_DIR = ROOT / "models" / "kb_text_index"
INTENT_MODEL_DIR = ROOT / "models" / "intent_classifier"
FUSION_DIR = ROOT / "models" / "fusion_mlp"
FIGURES = ROOT / "docs" / "figures"


# =============================================================================
# 1. Whisper Word Error Rate (overall + per accent)
# =============================================================================
def evaluate_whisper(asr: WhisperASR) -> dict:
    with AUDIO_MANIFEST.open(encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]

    by_accent: dict[str, list[float]] = defaultdict(list)
    all_wers: list[float] = []

    print(f"Transcribing {len(entries)} voice clips with Whisper...")
    for i, e in enumerate(entries, 1):
        path = ROOT / e["file"]
        trans = asr.transcribe(path)
        clip_wer = float(wer(e["text"].lower(), trans.text.lower()))
        all_wers.append(clip_wer)
        by_accent[e["accent"]].append(clip_wer)
        if i % 10 == 0 or i == len(entries):
            print(f"  {i}/{len(entries)} done — running mean WER "
                  f"{np.mean(all_wers):.3f}")

    accent_summary = {
        accent: {
            "n":      len(wers),
            "mean":   float(np.mean(wers)),
            "std":    float(np.std(wers)),
            "max":    float(np.max(wers)),
        }
        for accent, wers in sorted(by_accent.items())
    }
    return {
        "overall_mean_wer": float(np.mean(all_wers)),
        "overall_std_wer":  float(np.std(all_wers)),
        "n_clips":          len(all_wers),
        "per_accent":       accent_summary,
    }


# =============================================================================
# 2. CLIP retrieval accuracy (top-1, top-3) — image → KB record
# =============================================================================
def kb_category_lookup() -> dict[str, set[str]]:
    """category -> set of KB location ids that match it. Used to count any
    same-category match as 'correct'."""
    with KB_PATH.open(encoding="utf-8") as fh:
        locations = json.load(fh)["locations"]
    out: dict[str, set[str]] = defaultdict(set)
    for loc in locations:
        out[loc["category"]].add(loc["id"])
    # Image folder "reception" maps to the KB record with id "reception"
    # (which has category "student_service"). Patch the lookup so reception
    # photos count as correct when reception is returned.
    out["reception"].add("reception")
    return out


def evaluate_clip(clip: CLIPRetriever, kb_index: FAISSIndex) -> dict:
    images_dir = ROOT / "data" / "images"
    category_to_locs = kb_category_lookup()
    paths: list[tuple[Path, str]] = []
    for cat_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        for path in sorted(cat_dir.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                paths.append((path, cat_dir.name))

    print(f"Encoding {len(paths)} images with CLIP for retrieval eval...")
    per_category: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    overall_top1 = 0
    overall_top3 = 0

    BATCH = 16
    for i in range(0, len(paths), BATCH):
        batch = paths[i: i + BATCH]
        images = [Image.open(p).convert("RGB") for p, _ in batch]
        vectors = clip.encode_images(images)
        for vec, (path, category) in zip(vectors, batch):
            matches = kb_index.search(vec, k=3)[0]
            valid_locs = category_to_locs.get(category, set())
            ranked_ids = [rec.key for _score, rec in matches]
            top1_hit = ranked_ids[0] in valid_locs if ranked_ids else False
            top3_hit = any(r in valid_locs for r in ranked_ids[:3])
            per_category[category].append((top1_hit, top3_hit))
            if top1_hit:
                overall_top1 += 1
            if top3_hit:
                overall_top3 += 1

    per_cat = {
        c: {
            "n":     len(hits),
            "top1":  sum(h[0] for h in hits) / len(hits),
            "top3":  sum(h[1] for h in hits) / len(hits),
        }
        for c, hits in sorted(per_category.items())
    }
    return {
        "n_images":     len(paths),
        "overall_top1": overall_top1 / len(paths),
        "overall_top3": overall_top3 / len(paths),
        "per_category": per_cat,
    }


# =============================================================================
# 3. DistilBERT intent classifier (re-evaluate on val split)
# =============================================================================
def evaluate_intent_classifier() -> dict:
    from sklearn.metrics import (
        accuracy_score, classification_report,
        f1_score, precision_score, recall_score,
    )

    queries = load_corpus(TEXT_CORPUS)
    _train, val = stratified_split(queries, val_ratio=0.2, seed=42)

    print(f"Re-evaluating intent classifier on {len(val)} val queries...")
    clf = IntentClassifier.from_pretrained(INTENT_MODEL_DIR)

    y_true = [LABEL2ID[q["intent"]] for q in val]
    y_pred = [LABEL2ID[clf.predict(q["text"]).intent] for q in val]

    return {
        "n_val":     len(val),
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro",
                                     zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="macro",
                                  zero_division=0),
        "f1":        f1_score(y_true, y_pred, average="macro",
                              zero_division=0),
        "report":    classification_report(
            y_true, y_pred, target_names=INTENTS,
            digits=3, zero_division=0,
        ),
    }


# =============================================================================
# 4. Fusion MLP (re-evaluate held-out 50 examples)
# =============================================================================
def evaluate_fusion(text_embedder: TextEmbedder) -> dict:
    """Reconstruct the exact stratified split used during fusion training
    and report accuracy on the validation subset."""
    from sklearn.model_selection import train_test_split

    with KB_PATH.open(encoding="utf-8") as fh:
        locations = json.load(fh)["locations"]
    loc2idx = {loc["id"]: i for i, loc in enumerate(locations)}

    # Same canonical-mapping logic as in train_fusion.py
    cat2loc: dict[str, str] = {}
    for loc in locations:
        cat2loc.setdefault(loc["category"], loc["id"])
    cat2loc["reception"] = "reception"

    # Image-only samples
    img_index = FAISSIndex.load(IMG_INDEX_DIR)
    image_vectors = img_index.index.reconstruct_n(0, img_index.index.ntotal)

    X: list[np.ndarray] = []
    y: list[int] = []
    modes: list[str] = []
    for vec, rec in zip(image_vectors, img_index.records):
        category = rec.extra.get("category")
        loc_id = cat2loc.get(category)
        if not loc_id or loc_id not in loc2idx:
            continue
        X.append(build_joint_input(image_emb=vec, text_emb=None))
        y.append(loc2idx[loc_id])
        modes.append("image_only")

    # Text-only samples
    with TEXT_CORPUS.open(encoding="utf-8") as fh:
        queries = json.load(fh)["queries"]

    print(f"Encoding {len(queries)} text queries for fusion eval...")
    txt_vecs = np.zeros((len(queries), text_embedder.model.config.hidden_size),
                        dtype="float32")
    BATCH = 32
    for i in range(0, len(queries), BATCH):
        txt_vecs[i: i + BATCH] = text_embedder.encode(
            [q["text"] for q in queries[i: i + BATCH]]
        )
    for q, vec in zip(queries, txt_vecs):
        if q["target_location"] not in loc2idx:
            continue
        X.append(build_joint_input(image_emb=None, text_emb=vec))
        y.append(loc2idx[q["target_location"]])
        modes.append("text_only")

    X_arr = np.stack(X, axis=0)
    y_arr = np.array(y, dtype=np.int64)
    modes_arr = np.array(modes)

    # Reproduce the same split
    unique, counts = np.unique(y_arr, return_counts=True)
    rare = {int(c) for c, n in zip(unique, counts) if n < 2}
    indices = np.arange(len(y_arr))
    if rare:
        rare_mask = np.isin(y_arr, list(rare))
        keep_idx = indices[~rare_mask]
        _tr, val_idx = train_test_split(
            keep_idx, test_size=0.2,
            stratify=y_arr[~rare_mask], random_state=42,
        )
    else:
        _tr, val_idx = train_test_split(
            indices, test_size=0.2, stratify=y_arr, random_state=42,
        )

    # Load model & evaluate
    ckpt = FusionCheckpoint.load(FUSION_DIR)
    model = ckpt.build_model().eval()
    with torch.inference_mode():
        Xv = torch.from_numpy(X_arr[val_idx])
        yv = torch.from_numpy(y_arr[val_idx])
        logits = model(Xv)
    top1 = float(((torch.argmax(logits, dim=-1) == yv).float()).mean())
    _, top3_idx = logits.topk(3, dim=-1)
    top3 = float((top3_idx == yv.unsqueeze(1)).any(dim=1).float().mean())

    # Per-modality breakdown
    by_mode: dict[str, dict] = {}
    val_modes = modes_arr[val_idx]
    for mode in sorted(set(val_modes)):
        mask = val_modes == mode
        if mask.sum() == 0:
            continue
        Xm = torch.from_numpy(X_arr[val_idx][mask])
        ym = torch.from_numpy(y_arr[val_idx][mask])
        with torch.inference_mode():
            lm = model(Xm)
        m_top1 = float(((torch.argmax(lm, dim=-1) == ym).float()).mean())
        _, lm_top3 = lm.topk(3, dim=-1)
        m_top3 = float((lm_top3 == ym.unsqueeze(1)).any(dim=1).float().mean())
        by_mode[mode] = {
            "n":    int(mask.sum()),
            "top1": m_top1,
            "top3": m_top3,
        }

    return {
        "n_val":     int(len(val_idx)),
        "top1":      top1,
        "top3":      top3,
        "by_mode":   by_mode,
    }


# =============================================================================
# Plotting helpers
# =============================================================================
def plot_wer_by_accent(whisper_result: dict, out_path: Path) -> None:
    accents = list(whisper_result["per_accent"].keys())
    means = [whisper_result["per_accent"][a]["mean"] for a in accents]
    stds = [whisper_result["per_accent"][a]["std"] for a in accents]
    ns = [whisper_result["per_accent"][a]["n"] for a in accents]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    palette = ["#2b6cb0", "#38a169", "#d69e2e", "#805ad5", "#e53e3e", "#319795"]
    colors = [palette[i % len(palette)] for i in range(len(accents))]
    bars = ax.bar(accents, means, yerr=stds, capsize=4,
                  color=colors, edgecolor="#1a202c")
    ax.set_title("Whisper Word Error Rate by accent  "
                 f"(overall mean {whisper_result['overall_mean_wer']:.3f})",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Accent")
    ax.set_ylabel("Word Error Rate (lower is better)")
    ax.set_ylim(0, max(0.4, max(means) + max(stds) + 0.05))
    for bar, mean, n in zip(bars, means, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{mean:.3f}\n(n={n})", ha="center", va="bottom", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_clip_by_category(clip_result: dict, out_path: Path) -> None:
    cats = list(clip_result["per_category"].keys())
    top1 = [clip_result["per_category"][c]["top1"] for c in cats]
    top3 = [clip_result["per_category"][c]["top3"] for c in cats]
    ns = [clip_result["per_category"][c]["n"] for c in cats]

    x = np.arange(len(cats))
    w = 0.4
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(x - w / 2, top1, w, label="top-1", color="#2b6cb0", edgecolor="#1a365d")
    ax.bar(x + w / 2, top3, w, label="top-3", color="#319795", edgecolor="#234e52")
    for xi, n in zip(x, ns):
        ax.text(xi, 1.02, f"n={n}", ha="center", va="bottom",
                fontsize=8, color="#444")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Retrieval accuracy")
    ax.set_title("CLIP image → KB retrieval accuracy per category  "
                 f"(overall top-1 {clip_result['overall_top1']:.3f}, "
                 f"top-3 {clip_result['overall_top3']:.3f})",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_evaluation_summary(metrics: dict, out_path: Path) -> None:
    labels = [
        "CLIP top-1",
        "CLIP top-3",
        "Intent acc.",
        "Intent F1 (macro)",
        "Fusion top-1",
        "Fusion top-3",
        "Whisper (1 - WER)",
    ]
    values = [
        metrics["clip"]["overall_top1"],
        metrics["clip"]["overall_top3"],
        metrics["intent"]["accuracy"],
        metrics["intent"]["f1"],
        metrics["fusion"]["top1"],
        metrics["fusion"]["top3"],
        1.0 - metrics["whisper"]["overall_mean_wer"],
    ]
    colors = ["#2b6cb0", "#3182ce", "#38a169", "#2f855a",
              "#805ad5", "#6b46c1", "#d69e2e"]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = ax.bar(labels, values, color=colors, edgecolor="#1a202c")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.3f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title("Section 5 — Headline evaluation metrics by component",
                 fontsize=12, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_summary(metrics: dict, out_path: Path) -> None:
    lines = [
        "Section 5 — Consolidated evaluation results",
        "=" * 72,
        "",
        "Component                   Metric                 Value",
        "-" * 72,
        f"CLIP+FAISS retrieval        top-1 accuracy         {metrics['clip']['overall_top1']:.3f}",
        f"  (image -> KB record)      top-3 accuracy         {metrics['clip']['overall_top3']:.3f}",
        f"                            n images               {metrics['clip']['n_images']}",
        "",
        f"DistilBERT intent           accuracy               {metrics['intent']['accuracy']:.3f}",
        f"                            precision (macro)      {metrics['intent']['precision']:.3f}",
        f"                            recall (macro)         {metrics['intent']['recall']:.3f}",
        f"                            F1 (macro)             {metrics['intent']['f1']:.3f}",
        f"                            n val queries          {metrics['intent']['n_val']}",
        "",
        f"Whisper ASR                 mean WER               {metrics['whisper']['overall_mean_wer']:.3f}",
        f"                            std WER                {metrics['whisper']['overall_std_wer']:.3f}",
        f"                            n clips                {metrics['whisper']['n_clips']}",
        "",
        f"Fusion (end-to-end)         top-1 KB retrieval     {metrics['fusion']['top1']:.3f}",
        f"                            top-3 KB retrieval     {metrics['fusion']['top3']:.3f}",
        f"                            n val examples         {metrics['fusion']['n_val']}",
        "",
        "Fusion per-modality breakdown:",
    ]
    for mode, m in metrics["fusion"]["by_mode"].items():
        lines.append(
            f"  {mode:<14} n={m['n']:>3}  top-1={m['top1']:.3f}  top-3={m['top3']:.3f}"
        )

    lines.extend([
        "",
        "WER per accent:",
    ])
    for accent, summary in metrics["whisper"]["per_accent"].items():
        lines.append(
            f"  {accent:<24} n={summary['n']:>2}  mean={summary['mean']:.3f}  "
            f"std={summary['std']:.3f}  max={summary['max']:.3f}"
        )

    lines.extend([
        "",
        "CLIP retrieval per category:",
    ])
    for cat, m in metrics["clip"]["per_category"].items():
        lines.append(
            f"  {cat:<18} n={m['n']:>2}  top-1={m['top1']:.3f}  top-3={m['top3']:.3f}"
        )

    lines.extend([
        "",
        "Intent classifier per-class report:",
        metrics["intent"]["report"],
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("Loading models...")
    asr = WhisperASR(model_size="base")
    clip = CLIPRetriever()
    kb_index = FAISSIndex.load(KB_INDEX_DIR)
    text_embedder = TextEmbedder()

    print("\n--- Whisper WER (per accent) ---")
    whisper_metrics = evaluate_whisper(asr)

    print("\n--- CLIP retrieval ---")
    clip_metrics = evaluate_clip(clip, kb_index)

    print("\n--- DistilBERT intent ---")
    intent_metrics = evaluate_intent_classifier()

    print("\n--- Fusion MLP ---")
    fusion_metrics = evaluate_fusion(text_embedder)

    metrics = {
        "whisper": whisper_metrics,
        "clip":    clip_metrics,
        "intent":  intent_metrics,
        "fusion":  fusion_metrics,
    }

    # Dump raw JSON for downstream automation (e.g. the report's appendix).
    with (FIGURES / "evaluation_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)

    write_summary(metrics, FIGURES / "evaluation_summary.txt")
    plot_wer_by_accent(whisper_metrics, FIGURES / "wer_by_accent.png")
    plot_clip_by_category(clip_metrics, FIGURES / "clip_retrieval_per_category.png")
    plot_evaluation_summary(metrics, FIGURES / "evaluation_summary.png")

    print("\nWrote:")
    for name in ("evaluation_summary.txt", "evaluation_metrics.json",
                 "evaluation_summary.png", "wer_by_accent.png",
                 "clip_retrieval_per_category.png"):
        print(f"  docs/figures/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
