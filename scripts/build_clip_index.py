"""
Build the CLIP+FAISS indexes used by the chatbot's vision pipeline.

Two indexes are written to disk under ``models/``:

    models/kb_text_index/    — 20 vectors, one per knowledge-base location.
                                This is the primary retrieval target.

    models/campus_image_index/  — 50 vectors, one per campus photograph.
                                   Used for image→image similarity
                                   demonstrations (Section 2.1 "compare
                                   similar versus dissimilar locations") and
                                   as supporting evidence in the report.

After this script runs once, downstream code (demos, Streamlit app,
evaluation) can call ``FAISSIndex.load("models/kb_text_index")`` to reuse
the index without re-encoding.

Usage:
    python scripts/build_clip_index.py

The first run downloads ``openai/clip-vit-base-patch32`` from HuggingFace
(~600 MB). Subsequent runs reuse the local cache.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.clip_retriever import (   # noqa: E402
    CLIPRetriever, FAISSIndex, IndexRecord, kb_record_to_text,
)

KB_PATH = ROOT / "data" / "knowledge_base.json"
IMAGES_DIR = ROOT / "data" / "images"
MODELS_DIR = ROOT / "models"

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def collect_image_paths(images_dir: Path) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for cat_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        for path in sorted(cat_dir.iterdir()):
            if path.suffix.lower() in VALID_EXT:
                items.append((path, cat_dir.name))
    return items


def build_text_index(retriever: CLIPRetriever) -> FAISSIndex:
    with KB_PATH.open(encoding="utf-8") as fh:
        locations = json.load(fh)["locations"]

    print(f"Encoding {len(locations)} KB text descriptions with CLIP...")
    texts = [kb_record_to_text(loc) for loc in locations]
    vectors = retriever.encode_texts(texts)

    records = [
        IndexRecord(
            kind="kb_text",
            key=loc["id"],
            label=loc["name"],
            extra={
                "category": loc["category"],
                "relative_reference": loc.get("relative_reference", ""),
                "opening_hours": loc.get("opening_hours", {}),
                "description": loc.get("description", ""),
            },
        )
        for loc in locations
    ]

    index = FAISSIndex(dim=vectors.shape[1])
    index.add(vectors, records)
    return index


def build_image_index(retriever: CLIPRetriever) -> FAISSIndex:
    paths = collect_image_paths(IMAGES_DIR)
    print(f"Encoding {len(paths)} campus images with CLIP...")

    # Batch encode to keep memory predictable.
    BATCH = 16
    all_vectors = []
    all_records = []
    for i in range(0, len(paths), BATCH):
        batch_paths = paths[i: i + BATCH]
        images = [Image.open(p).convert("RGB") for p, _ in batch_paths]
        vectors = retriever.encode_images(images)
        all_vectors.append(vectors)
        for path, category in batch_paths:
            all_records.append(IndexRecord(
                kind="image",
                key=str(path.relative_to(ROOT)).replace("\\", "/"),
                label=path.name,
                extra={"category": category},
            ))
        print(f"  batch {i // BATCH + 1}: encoded {len(batch_paths)} images")

    import numpy as np
    vectors = np.concatenate(all_vectors, axis=0)
    index = FAISSIndex(dim=vectors.shape[1])
    index.add(vectors, all_records)
    return index


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading CLIP (openai/clip-vit-base-patch32) on CPU...")
    retriever = CLIPRetriever()

    kb_index = build_text_index(retriever)
    kb_index.save(MODELS_DIR / "kb_text_index")
    print(f"Wrote {len(kb_index.records)} KB-text vectors to "
          f"models/kb_text_index/\n")

    image_index = build_image_index(retriever)
    image_index.save(MODELS_DIR / "campus_image_index")
    print(f"Wrote {len(image_index.records)} image vectors to "
          f"models/campus_image_index/")

    print("\nDone. Indexes are ready for use by demo scripts and the "
          "Streamlit app.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
