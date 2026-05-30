"""
Section 4.2 — End-to-end speech + NLP demo.

Runs the full text/audio-side pipeline on 6 sample voice clips, one per
accent in the synthetic voice subset:

    audio file (mp3)
        │
        ▼   Whisper (base, CPU)
    transcribed text          ─── Word Error Rate vs. ground truth
        │
        ▼   DistilBERT intent classifier (fine-tuned)
    predicted intent + top-3 probabilities
        │
        ▼   DistilBERT-SQuAD extractive QA on the KB record matching the
            query's target_location (taken from the audio manifest, which
            stores the ground-truth intent → location mapping)
    extracted answer span

Outputs:
    docs/figures/speech_nlp_demo.txt
        Tabular per-clip results — used in the report's Section 4.2.

Usage:
    python scripts/demo_speech_nlp.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from jiwer import wer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.intent_classifier import IntentClassifier      # noqa: E402
from src.models.qa_extractor import QAExtractor, kb_record_to_qa_context  # noqa: E402
from src.models.whisper_asr import WhisperASR                 # noqa: E402

AUDIO_MANIFEST = ROOT / "data" / "audio" / "manifest.json"
KB_PATH = ROOT / "data" / "knowledge_base.json"
INTENT_MODEL_DIR = ROOT / "models" / "intent_classifier"
OUTPUT = ROOT / "docs" / "figures" / "speech_nlp_demo.txt"

# A question template per intent — we ask the QA model the natural-language
# version of the user's intent against the matched KB record's context.
INTENT_QUESTIONS = {
    "find_location":    "Where is this located?",
    "ask_hours":        "What are the opening hours?",
    "find_event":       "What events are scheduled?",
    "ask_contact":      "How can it be contacted?",
    "ask_description":  "What is the description?",
    "ask_directions":   "How do I get there?",
}

SEED = 7


def pick_one_per_accent(entries: list[dict], seed: int) -> list[dict]:
    by_accent: dict[str, list[dict]] = {}
    for e in entries:
        by_accent.setdefault(e["accent"], []).append(e)
    rng = random.Random(seed)
    return [rng.choice(clips) for accent, clips in sorted(by_accent.items())]


def main() -> int:
    if not INTENT_MODEL_DIR.exists():
        print("Intent classifier not found — run scripts/train_intent_classifier.py first.",
              file=sys.stderr)
        return 1

    with AUDIO_MANIFEST.open(encoding="utf-8") as fh:
        audio_manifest = json.load(fh)
    with KB_PATH.open(encoding="utf-8") as fh:
        kb = {loc["id"]: loc for loc in json.load(fh)["locations"]}

    selected = pick_one_per_accent(audio_manifest["entries"], SEED)
    print(f"Selected {len(selected)} clips (one per accent)\n")

    print("Loading Whisper (base)...")
    asr = WhisperASR(model_size="base")

    print("Loading fine-tuned intent classifier...")
    intent = IntentClassifier.from_pretrained(INTENT_MODEL_DIR)

    print("Loading DistilBERT-SQuAD for extractive QA...\n")
    qa = QAExtractor()

    lines: list[str] = [
        "Section 4.2 — Speech + NLP end-to-end demo",
        "=" * 72,
    ]
    wers: list[float] = []
    intent_hits = 0

    for i, clip in enumerate(selected, 1):
        path = ROOT / clip["file"]
        gt = clip["text"]
        gt_intent = clip["intent"]
        loc_id = clip["target_location"]

        print(f"--- [{i}] {clip['accent']} | {Path(clip['file']).name}")

        # Whisper transcription
        trans = asr.transcribe(path)
        clip_wer = wer(gt.lower(), trans.text.lower())
        wers.append(clip_wer)

        # Intent classification
        pred = intent.predict(trans.text)
        hit = "✓" if pred.intent == gt_intent else "✗"
        if pred.intent == gt_intent:
            intent_hits += 1

        # Extractive QA on the matching KB record
        record = kb[loc_id]
        context = kb_record_to_qa_context(record)
        question = INTENT_QUESTIONS[pred.intent]
        qa_result = qa.answer(question, context)

        lines.extend([
            f"\nClip {i}  ({clip['accent']})  {Path(clip['file']).name}",
            f"  ground-truth text   : {gt!r}",
            f"  whisper transcript  : {trans.text!r}",
            f"  WER                 : {clip_wer:.3f}",
            f"  ground-truth intent : {gt_intent}",
            f"  predicted intent {hit}: {pred.intent}  "
            f"(confidence {pred.confidence:.3f})",
            f"  QA question        : {question}",
            f"  QA answer          : {qa_result.answer!r}  (score {qa_result.score:.3f})",
            f"  matched KB location : {record['name']} (id={loc_id})",
        ])

    summary_lines = [
        "",
        "Summary:",
        f"  average WER across {len(wers)} clips : {sum(wers) / len(wers):.3f}",
        f"  intent accuracy                       : "
        f"{intent_hits}/{len(selected)}  ({100 * intent_hits / len(selected):.1f}%)",
    ]
    lines.extend(summary_lines)

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nWrote: {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
