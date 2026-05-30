"""
Section 3 — Preprocessing demonstration.

Runs the three preprocessing pipelines defined in src/preprocessing/ on real
data and saves sample outputs that can be dropped straight into the report.
The assignment brief for Section 3 requires "code snippets and sample
outputs that illustrate your preprocessing steps" — this script produces
those outputs in a single command.

Outputs:
    docs/figures/preprocessing_text_sample.txt
        Before/after sample for the text pipeline (cleaning, tokenisation,
        stop-word removal, optional stemming) and the train/val split sizes.

    docs/figures/preprocessing_audio_mfcc.png
        Mel-spectrogram-style heat-map of MFCCs for one example voice clip.

    docs/figures/preprocessing_image_augment.png
        Original image plus four random augmentations (training transform).

    docs/figures/preprocessing_summary.txt
        Plain-text summary of tensor shapes and dataset counts.

Usage:
    python scripts/demo_preprocessing.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import audio as audio_pp     # noqa: E402
from src.preprocessing import image as image_pp     # noqa: E402
from src.preprocessing import text as text_pp       # noqa: E402

TEXT_CORPUS = ROOT / "data" / "text" / "faq_corpus.json"
AUDIO_MANIFEST = ROOT / "data" / "audio" / "manifest.json"
IMAGES_DIR = ROOT / "data" / "images"
FIGURES = ROOT / "docs" / "figures"


def demo_text() -> dict:
    queries = text_pp.load_corpus(TEXT_CORPUS)
    sample_ids = ["q001", "q002", "q003"]
    samples = [q for q in queries if q["id"] in sample_ids]

    lines: list[str] = [
        "Section 3.3 — Text preprocessing demonstration",
        "=" * 64,
    ]
    for q in samples:
        pq = text_pp.preprocess_query(q, stem=True)
        lines.extend([
            f"\n[ {pq.id} | intent={pq.intent} | target={pq.target_location} ]",
            f"  raw           : {pq.text}",
            f"  cleaned       : {pq.cleaned}",
            f"  tokens        : {pq.tokens}",
            f"  no stop-words : {pq.tokens_no_stop}",
            f"  stems         : {pq.stems}",
        ])

    train, val = text_pp.stratified_split(queries, val_ratio=0.2, seed=42)
    lines.extend([
        "",
        "Stratified train/val split (seed=42, val_ratio=0.2)",
        f"  train : {len(train)}",
        f"  val   : {len(val)}",
        "",
        "Per-intent counts in train split:",
    ])
    counts: dict[str, int] = {}
    for q in train:
        counts[q["intent"]] = counts.get(q["intent"], 0) + 1
    for intent, n in sorted(counts.items()):
        lines.append(f"  {intent:<18} {n:>3}")

    (FIGURES / "preprocessing_text_sample.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return {"train_n": len(train), "val_n": len(val), "samples": len(samples)}


def demo_audio() -> dict:
    with AUDIO_MANIFEST.open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    first = manifest["entries"][0]
    path = ROOT / first["file"]

    feature = audio_pp.process_clip(path)
    waveform, sr = audio_pp.load_audio(path)

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2),
                             gridspec_kw={"height_ratios": [1, 2]})

    t = np.arange(len(waveform)) / sr
    axes[0].plot(t, waveform, color="#2b6cb0", linewidth=0.6)
    axes[0].set_title(
        f"Raw waveform — {Path(first['file']).name}  "
        f"({feature.duration_sec:.2f} s, sr={sr} Hz)",
        fontsize=11, fontweight="bold",
    )
    axes[0].set_xlabel("Seconds")
    axes[0].set_ylabel("Amplitude")
    axes[0].spines[["top", "right"]].set_visible(False)

    im = axes[1].imshow(
        feature.mfcc, aspect="auto", origin="lower", cmap="viridis",
    )
    axes[1].set_title(
        f"MFCCs ({feature.n_mfcc} coefficients × "
        f"{feature.mfcc.shape[1]} frames, per-coef z-score normalised)",
        fontsize=11, fontweight="bold",
    )
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("MFCC coefficient")
    fig.colorbar(im, ax=axes[1], label="normalised value")

    fig.tight_layout()
    fig.savefig(FIGURES / "preprocessing_audio_mfcc.png", dpi=150)
    plt.close(fig)

    return {
        "file": first["file"],
        "duration_sec": round(feature.duration_sec, 2),
        "sr": sr,
        "mfcc_shape": list(feature.mfcc.shape),
        "intent": first["intent"],
        "accent": first["accent"],
    }


def demo_image() -> dict:
    # Pick a representative image — the Alte Post exterior is a good single shot.
    sample = IMAGES_DIR / "main_building" / "alte_post_exterior.jpg"
    if not sample.exists():
        # Fallback: first image we can find anywhere.
        for path in IMAGES_DIR.rglob("*.jpg"):
            sample = path
            break

    inference_tx = image_pp.build_clip_transforms()
    training_tx = image_pp.build_training_transforms()

    original = Image.open(sample).convert("RGB")
    inference_tensor = inference_tx(original)
    augmented = [training_tx(original) for _ in range(4)]

    def to_display(tensor):
        arr = tensor.permute(1, 2, 0).numpy()
        mu = np.array(image_pp.CLIP_MEAN)
        sd = np.array(image_pp.CLIP_STD)
        arr = arr * sd + mu
        return np.clip(arr, 0, 1)

    fig, axes = plt.subplots(1, 6, figsize=(15, 3.2))
    axes[0].imshow(original)
    axes[0].set_title("Original", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(to_display(inference_tensor))
    axes[1].set_title("Inference tx\n(resize+centre-crop)", fontsize=9)
    axes[1].axis("off")

    for i, tensor in enumerate(augmented):
        axes[2 + i].imshow(to_display(tensor))
        axes[2 + i].set_title(f"Train aug #{i + 1}", fontsize=9)
        axes[2 + i].axis("off")

    fig.suptitle(
        "Section 3.1 — Image preprocessing "
        "(inference vs. random augmentation samples)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURES / "preprocessing_image_augment.png", dpi=140)
    plt.close(fig)

    # Build a small DataLoader to demonstrate batching.
    dataset, loader = image_pp.build_dataloader(
        IMAGES_DIR, batch_size=8, transform=inference_tx
    )
    first_batch_tensor, labels, _paths = next(iter(loader))

    return {
        "sample_image": str(sample.relative_to(ROOT)),
        "inference_tensor_shape": list(inference_tensor.shape),
        "dataset_size": len(dataset),
        "first_batch_tensor_shape": list(first_batch_tensor.shape),
        "first_batch_labels": labels,
    }


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("--- Text pipeline ---")
    text_summary = demo_text()
    for k, v in text_summary.items():
        print(f"  {k}: {v}")

    print("\n--- Audio pipeline ---")
    audio_summary = demo_audio()
    for k, v in audio_summary.items():
        print(f"  {k}: {v}")

    print("\n--- Image pipeline ---")
    image_summary = demo_image()
    for k, v in image_summary.items():
        print(f"  {k}: {v}")

    summary_lines = [
        "Section 3 — Preprocessing summary",
        "=" * 60,
        "",
        "Text pipeline:",
        f"  train queries     : {text_summary['train_n']}",
        f"  validation queries: {text_summary['val_n']}",
        f"  illustrated samples: {text_summary['samples']}",
        "",
        "Audio pipeline:",
        f"  example clip      : {audio_summary['file']}",
        f"  duration (s)      : {audio_summary['duration_sec']}",
        f"  sample rate (Hz)  : {audio_summary['sr']}",
        f"  MFCC tensor shape : {audio_summary['mfcc_shape']}",
        f"  intent / accent   : {audio_summary['intent']} / {audio_summary['accent']}",
        "",
        "Image pipeline:",
        f"  example image           : {image_summary['sample_image']}",
        f"  inference tensor shape  : {image_summary['inference_tensor_shape']}",
        f"  dataset size            : {image_summary['dataset_size']}",
        f"  first batch tensor shape: {image_summary['first_batch_tensor_shape']}",
        f"  first batch labels      : {image_summary['first_batch_labels']}",
    ]
    (FIGURES / "preprocessing_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )
    print("\nWrote sample outputs to docs/figures/:")
    for name in ("preprocessing_text_sample.txt", "preprocessing_audio_mfcc.png",
                 "preprocessing_image_augment.png", "preprocessing_summary.txt"):
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
