"""
Section 2.2 — Generate the campus FAQ corpus.

Produces ~200 labelled queries by combining intent-specific phrasing templates
with the 20 knowledge-base locations. Each query is tagged with:
    - intent (one of 6)
    - target_location (KB id, where applicable)
    - phrasing_style (formal / casual / abbreviated) for downstream analysis

Output: data/text/faq_corpus.json

This corpus is the training/evaluation data for the DistilBERT intent
classifier (Section 4.2) and also the source pool that the voice-generation
script samples from to produce audio clips (Section 2.2).

The generator is deterministic (fixed random seed) so re-running produces an
identical corpus — important for reproducibility in the report.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = ROOT / "data" / "knowledge_base.json"
OUT_DIR = ROOT / "data" / "text"
OUT_PATH = OUT_DIR / "faq_corpus.json"

SEED = 42  # Deterministic corpus generation
TARGET_TOTAL = 200


# Phrasing templates per intent. {name} is filled in per location.
# Each template tagged with a phrasing_style for vocabulary-distribution analysis.
TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "find_location": [
        ("Where is the {name}?",                                 "formal"),
        ("Where is {name} located?",                             "formal"),
        ("Can you tell me where the {name} is?",                 "formal"),
        ("How do I find the {name}?",                            "formal"),
        ("I'm looking for the {name}",                           "casual"),
        ("Point me to the {name} please",                        "casual"),
        ("Where's the {name}?",                                  "casual"),
        ("{name} — where?",                                      "abbreviated"),
        ("{name} location",                                      "abbreviated"),
        ("Which floor is the {name} on?",                        "formal"),
    ],
    "ask_hours": [
        ("What are the opening hours of the {name}?",            "formal"),
        ("When does the {name} open?",                           "formal"),
        ("When does the {name} close?",                          "formal"),
        ("Is the {name} open today?",                            "casual"),
        ("Is the {name} open on weekends?",                      "casual"),
        ("Is the {name} open on Sundays?",                       "casual"),
        ("Can I use the {name} in the evening?",                 "casual"),
        ("{name} hours?",                                        "abbreviated"),
        ("{name} timings",                                       "abbreviated"),
        ("What time does the {name} shut?",                      "casual"),
    ],
    "find_event": [
        ("Are there any events at the {name}?",                  "formal"),
        ("What's happening at the {name} this week?",            "casual"),
        ("Any upcoming events at the {name}?",                   "casual"),
        ("Show me events at the {name}",                         "casual"),
        ("Is there anything on at the {name} today?",            "casual"),
        ("What events are scheduled in the {name}?",             "formal"),
        ("{name} events",                                        "abbreviated"),
        ("Tell me about events at the {name}",                   "formal"),
    ],
    "ask_contact": [
        ("How do I contact the {name}?",                         "formal"),
        ("What is the phone number for the {name}?",             "formal"),
        ("Who do I email at the {name}?",                        "casual"),
        ("Email for the {name}?",                                "abbreviated"),
        ("Contact details for the {name}",                       "formal"),
        ("Who works at the {name}?",                             "casual"),
        ("How can I reach the {name}?",                          "formal"),
    ],
    "ask_description": [
        ("What is the {name}?",                                  "formal"),
        ("Tell me about the {name}",                             "casual"),
        ("Describe the {name}",                                  "formal"),
        ("What does the {name} do?",                             "casual"),
        ("What's the {name} for?",                               "casual"),
        ("Can you describe the {name}?",                         "formal"),
        ("{name} description",                                   "abbreviated"),
        ("What kind of place is the {name}?",                    "casual"),
    ],
    "ask_directions": [
        ("How do I get to the {name}?",                          "formal"),
        ("Give me directions to the {name}",                     "formal"),
        ("Take me to the {name}",                                "casual"),
        ("How do I walk to the {name} from reception?",          "formal"),
        ("Best route to the {name}?",                            "casual"),
        ("Directions to {name}",                                 "abbreviated"),
        ("Navigate me to the {name}",                            "casual"),
    ],
}


def load_locations() -> list[dict]:
    with KB_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)["locations"]


def display_name(location: dict) -> str:
    """Return a short conversational version of the location name."""
    raw = location["name"]
    # Strip redundant prefixes; capitalise consistently.
    for prefix in ("BSBI ", "Main "):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    return raw


def main() -> int:
    rng = random.Random(SEED)
    locations = load_locations()

    # Compute the number of queries per intent so that totals ~ TARGET_TOTAL.
    # Distribute across 6 intents with slight weighting toward find_location
    # (the most common real query).
    intent_weights = {
        "find_location":   0.25,
        "ask_hours":       0.20,
        "find_event":      0.15,
        "ask_contact":     0.13,
        "ask_description": 0.15,
        "ask_directions":  0.12,
    }
    target_per_intent = {
        intent: round(TARGET_TOTAL * w)
        for intent, w in intent_weights.items()
    }

    queries: list[dict] = []
    qid = 0
    for intent, target in target_per_intent.items():
        templates = TEMPLATES[intent]
        # For each location, randomly pick template(s) so coverage is uniform.
        # Cycle through locations until we hit target.
        loc_pool = list(locations)
        per_loc = max(1, target // len(loc_pool))
        for loc in loc_pool:
            picks = rng.sample(templates, k=min(per_loc + 1, len(templates)))
            for template, style in picks[:per_loc + 1]:
                if sum(1 for q in queries if q["intent"] == intent) >= target:
                    break
                name = display_name(loc).lower()
                text = template.format(name=name)
                # Capitalise first character only.
                text = text[0].upper() + text[1:] if text else text
                qid += 1
                queries.append({
                    "id": f"q{qid:03d}",
                    "text": text,
                    "intent": intent,
                    "target_location": loc["id"],
                    "phrasing_style": style,
                })

    # Shuffle so train/val splits later won't be intent-grouped.
    rng.shuffle(queries)
    # Re-id after shuffle for clean ordering.
    for i, q in enumerate(queries, start=1):
        q["id"] = f"q{i:03d}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "purpose": (
            "Section 2.2 — Labelled FAQ corpus for the campus chatbot. Each "
            "query is tagged with intent and target knowledge-base location. "
            "Used to fine-tune the DistilBERT intent classifier (Section 4.2) "
            "and as the source pool for synthetic voice generation."
        ),
        "intents": list(intent_weights.keys()),
        "total_queries": len(queries),
        "seed": SEED,
        "generated_by": "scripts/generate_text_corpus.py",
        "queries": queries,
    }
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    print(f"Wrote {OUT_PATH.relative_to(ROOT)}  ({len(queries)} queries)")
    counts: dict[str, int] = {}
    for q in queries:
        counts[q["intent"]] = counts.get(q["intent"], 0) + 1
    for intent in intent_weights:
        print(f"  {intent:<18} {counts.get(intent, 0):>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
