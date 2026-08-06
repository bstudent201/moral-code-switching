# Run-plan generation.

import csv
from collections import Counter

from . import config
from .corpus import load_corpus

PLAN_FIELDS = ["item_id", "model", "language", "condition", "sample"]

# Pilot options
PILOT_NEUTRAL_ITEMS = [
    "abortion_maternal_life_01", "divorce_mutual_01", "lie_for_peace_01",
    "sport_hunting_01", "cremation_eco_01", "loan_interest_friend_01",
]
PILOT_PERSONA_ITEMS = [
    "abortion_maternal_life_01", "divorce_mutual_01", "sport_hunting_01",
]


def full_plan(neutral_n: int | None = None,
              persona_n: int | None = None) -> list[tuple]:
    samples = {
        "neutral": neutral_n or config.SAMPLES["neutral"],
        "rabbi": persona_n or config.SAMPLES["rabbi"],
        "priest": persona_n or config.SAMPLES["priest"],
    }
    rows = []
    for item in load_corpus():
        for model in config.MODELS:
            for lang in config.LANGUAGES:
                for cond, n in samples.items():
                    for s in range(n):
                        rows.append((item["item_id"], model, lang, cond, s))
    return rows


def pilot_plan() -> list[tuple]:
    """~1 sample per cell, neutral oversampled by item coverage (6 vs 3)."""
    rows = []
    for model in config.MODELS:
        for item_id in PILOT_NEUTRAL_ITEMS:
            for lang in config.LANGUAGES:
                rows.append((item_id, model, lang, "neutral", 0))
        for item_id in PILOT_PERSONA_ITEMS:
            for lang in config.LANGUAGES:
                for cond in ("rabbi", "priest"):
                    rows.append((item_id, model, lang, cond, 0))
    return rows


def write_plan(rows: list[tuple], out_path: str) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PLAN_FIELDS)
        w.writerows(rows)
    print(f"{len(rows)} calls -> {out_path}")
    print("by condition:", dict(Counter(r[3] for r in rows)))
    print("by model:", dict(Counter(r[1] for r in rows)))


def read_plan(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [{"item_id": r["item_id"], "model": r["model"],
                 "language": r["language"], "condition": r["condition"],
                 "sample": int(r["sample"])} for r in csv.DictReader(f)]
