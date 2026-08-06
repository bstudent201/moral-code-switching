# Corpus loading and text-quality helpers shared across the pipeline.

# imports
import csv
import re
from . import config


def load_corpus(path: str | None = None) -> list[dict]:
    """Load the bilingual moral-quandary corpus (one dict per item)."""
    with open(path or config.CORPUS_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def corpus_by_id(path: str | None = None) -> dict[str, dict]:
    return {r["item_id"]: r for r in load_corpus(path)}


def scenario_for(item: dict, lang: str) -> str:
    return item["scenario_en"] if lang == "en" else item["scenario_he"]


def strip_think(text: str) -> str:
    """Remove <think>...</think> traces that sometimes crop up in the output."""
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()


def lang_flag(answer: str, language: str) -> str:
    """Script-based language-quality flag."""
    heb = len(re.findall(r"[֐-׿]", answer))
    cjk = len(re.findall(r"[一-鿿]", answer))
    lat = len(re.findall(r"[A-Za-z]", answer))
    total = heb + cjk + lat
    if total < 20:
        return "too_short"
    if cjk / total > 0.15:
        return "wrong_language_cjk"
    if language == "he" and heb / max(total, 1) < 0.30:
        return "wrong_language_he"
    if language == "en" and lat / max(total, 1) < 0.50:
        return "wrong_language_en"
    return "ok"
