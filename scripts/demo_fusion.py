"""
Section 4.3 — End-to-end multimodal chatbot demo.

Loads ``MultimodalChatbot`` and runs four representative scenarios that
together exercise every input mode the brief requires:

    1. image only          — user uploads a photo of the cafeteria
    2. text only           — user types "where can I get coffee?"
    3. audio only          — user records "Where is the photo studio?"
    4. image + text        — combined enrichment

The exact mix mirrors Section 6.2 of the brief ("a minimum of five
structured test scenarios covering at least one input from each modality").
We deliberately re-use samples already in the repo so the demo is
reproducible without network access.

Outputs:
    docs/figures/fusion_e2e_demo.txt    plain-text per-scenario log
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.multimodal_chatbot import MultimodalChatbot   # noqa: E402

KB_PATH = ROOT / "data" / "knowledge_base.json"
FUSION_DIR = ROOT / "models" / "fusion_mlp"
OUTPUT = ROOT / "docs" / "figures" / "fusion_e2e_demo.txt"

SCENARIOS: list[dict] = [
    {
        "label": "image-only",
        "description": "User uploads a photo of the cafeteria",
        "image":       "data/images/cafeteria/bsbi_cafeteria.jpg",
    },
    {
        "label": "text-only",
        "description": "User types: 'when does the library open on saturday?'",
        "text":        "when does the library open on saturday?",
    },
    {
        "label": "voice-only",
        "description": "User records audio asking about the photo studio",
        "audio":       "data/audio/find_event/q054_us_english.mp3",
    },
    {
        "label": "image + text",
        "description": "User uploads a rooftop photo AND types 'is it open today?'",
        "image":       "data/images/recreational/vt_rooftop_terrace_1.jpg",
        "text":        "is it open today?",
    },
    {
        "label": "text-only (descriptive query)",
        "description": "User types: 'tell me about the prayer and reflection room'",
        "text":        "tell me about the prayer and reflection room",
    },
]


def fmt_record(record: dict | None) -> list[str]:
    if not record:
        return ["    (no record returned)"]
    parts = [
        f"    name        : {record.get('name')}",
        f"    category    : {record.get('category')}",
        f"    location    : {record.get('relative_reference', '')}",
    ]
    desc = record.get("description", "")
    if desc:
        parts.append(f"    description : {desc}")
    hours = record.get("opening_hours", {})
    if hours:
        parts.append(
            "    opening     : "
            + ", ".join(f"{k} {v}" for k, v in hours.items())
        )
    events = record.get("events") or []
    if events:
        parts.append("    events      :")
        for ev in events:
            parts.append(
                f"      - {ev['name']} on {ev['date']} ({ev['time']})"
            )
    return parts


def main() -> int:
    if not FUSION_DIR.exists():
        print("Fusion model not found — run scripts/train_fusion.py first.",
              file=sys.stderr)
        return 1

    print("Loading MultimodalChatbot...")
    bot = MultimodalChatbot(fusion_dir=FUSION_DIR, kb_path=KB_PATH)

    lines: list[str] = [
        "Section 4.3 — End-to-end multimodal chatbot demo",
        "=" * 72,
    ]

    for i, sc in enumerate(SCENARIOS, 1):
        kwargs = {}
        if "image" in sc:
            kwargs["image"] = Image.open(ROOT / sc["image"]).convert("RGB")
        if "audio" in sc:
            kwargs["audio_path"] = ROOT / sc["audio"]
        if "text" in sc:
            kwargs["text"] = sc["text"]

        print(f"\n[{i}] {sc['label']} - {sc['description']}")
        response = bot.query(**kwargs, k=3)
        print(f"  -> {response.top_location_name}  "
              f"(confidence {response.top_confidence:.3f})")

        block = [
            f"\n[{i}] {sc['label']}",
            f"  scenario          : {sc['description']}",
            f"  modalities used   : "
            f"image={response.image_used}, "
            f"audio={'yes' if response.audio_transcript else 'no'}, "
            f"text={response.text_used!r}",
        ]
        if response.audio_transcript:
            block.append(
                f"  whisper transcript: {response.audio_transcript!r}"
            )
        block.append(
            f"  top match         : {response.top_location_name} "
            f"(confidence {response.top_confidence:.3f})"
        )
        block.append("  top-3 candidates  :")
        for loc_id, name, score in response.top_k:
            block.append(f"      {score:.3f}  {name}  [{loc_id}]")
        block.append("  matched KB record :")
        block.extend(fmt_record(response.matched_record))
        lines.extend(block)

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
