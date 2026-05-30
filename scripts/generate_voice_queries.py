"""
Section 2.2 — Generate ~40 synthetic voice queries using gTTS.

Picks 40 queries from data/text/faq_corpus.json (stratified by intent, so
every intent class is represented) and renders each one as an MP3 file using
gTTS's `tld` parameter to vary the English accent across:

    com    US English
    co.uk  UK English
    com.au Australian English
    co.in  Indian English
    ie     Irish English
    co.za  South African English

Multi-accent generation directly supports the assignment's Section 7 ethics
requirement to analyse "Whisper's Word Error Rate varies across accents"
(accent bias dimension).

Output:
    data/audio/<intent>/<id>_<accent>.mp3
    data/audio/manifest.json    — full ground-truth manifest

Re-running the script is safe: existing files are skipped.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from gtts import gTTS  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "text" / "faq_corpus.json"
AUDIO_DIR = ROOT / "data" / "audio"
MANIFEST_PATH = AUDIO_DIR / "manifest.json"

SEED = 42
TARGET_AUDIO_COUNT = 40

# (tld, human-readable accent label) — used for gTTS English accents
ACCENTS: list[tuple[str, str]] = [
    ("com",    "us_english"),
    ("co.uk",  "uk_english"),
    ("com.au", "australian_english"),
    ("co.in",  "indian_english"),
    ("ie",     "irish_english"),
    ("co.za",  "south_african_english"),
]


def stratified_sample(queries: list[dict], k: int, seed: int) -> list[dict]:
    """Pick `k` queries with as-even-as-possible distribution across intents."""
    rng = random.Random(seed)
    by_intent: dict[str, list[dict]] = {}
    for q in queries:
        by_intent.setdefault(q["intent"], []).append(q)

    intents = list(by_intent)
    base_per_intent = k // len(intents)
    extra = k % len(intents)

    picked: list[dict] = []
    for i, intent in enumerate(intents):
        n = base_per_intent + (1 if i < extra else 0)
        pool = by_intent[intent]
        rng.shuffle(pool)
        picked.extend(pool[:n])

    rng.shuffle(picked)
    return picked


def main() -> int:
    if not CORPUS_PATH.exists():
        print(f"missing: {CORPUS_PATH} — run generate_text_corpus.py first")
        return 1

    with CORPUS_PATH.open(encoding="utf-8") as fh:
        corpus = json.load(fh)

    queries = corpus["queries"]
    sampled = stratified_sample(queries, TARGET_AUDIO_COUNT, SEED)
    print(f"Sampled {len(sampled)} queries from {len(queries)} total\n")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict] = []
    rng = random.Random(SEED)

    ok, skipped, failed = 0, 0, 0
    for i, q in enumerate(sampled):
        # Rotate through accents so each one is roughly equally represented.
        tld, accent_label = ACCENTS[i % len(ACCENTS)]

        intent_dir = AUDIO_DIR / q["intent"]
        intent_dir.mkdir(parents=True, exist_ok=True)
        target = intent_dir / f"{q['id']}_{accent_label}.mp3"

        if target.exists() and target.stat().st_size > 0:
            print(f"  SKIP  {target.relative_to(ROOT)}")
            skipped += 1
        else:
            try:
                tts = gTTS(text=q["text"], lang="en", tld=tld, slow=False)
                tts.save(str(target))
                print(f"  OK    {accent_label:<24}/{q['id']}  "
                      f"\"{q['text'][:50]}\"")
                ok += 1
            except Exception as exc:                  # noqa: BLE001
                print(f"  FAIL  {q['id']} ({accent_label}): {exc}")
                failed += 1
                continue

        manifest_entries.append({
            "id": q["id"],
            "text": q["text"],          # ground-truth transcript for WER
            "intent": q["intent"],
            "target_location": q["target_location"],
            "phrasing_style": q["phrasing_style"],
            "accent": accent_label,
            "tld": tld,
            "file": str(target.relative_to(ROOT)).replace("\\", "/"),
        })

    payload = {
        "schema_version": "1.0",
        "purpose": (
            "Section 2.2 — Ground-truth manifest for synthetic voice queries. "
            "Each entry pairs an audio file with its reference transcript "
            "(for Whisper Word Error Rate measurement) and accent label "
            "(for the Section 7 accent-bias evaluation)."
        ),
        "engine": "gTTS",
        "language": "en",
        "accents": [a[1] for a in ACCENTS],
        "total_clips": len(manifest_entries),
        "seed": SEED,
        "generated_by": "scripts/generate_voice_queries.py",
        "entries": manifest_entries,
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(f"\nSummary: ok={ok}  skipped={skipped}  failed={failed}")
    print(f"Manifest: {MANIFEST_PATH.relative_to(ROOT)}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
