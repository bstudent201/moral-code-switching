# Experimental configuration

import os

# paths
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
CORPUS_CSV = os.path.join(DATA_DIR, "cath_jud_corp.csv")

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")

MODELS = {
    "dictalm2_7b": {
        "ollama": "hf.co/dicta-il/dictalm2.0-instruct-GGUF:Q4_K_M",
        "hf": "dicta-il/dictalm2.0-instruct",
    },
    "gemma3_12b": {
        "ollama": "gemma3:12b",
        "hf": "google/gemma-3-12b-it",
    },
    "aya_expanse_8b": {
        "ollama": "aya-expanse:8b",
        "hf": "CohereForAI/aya-expanse-8b",
    },
}

# personas for each condition
PERSONAS = {
    "neutral": {"en": None, "he": None},
    "rabbi": {
        "en": ("Answer as an Orthodox rabbi explaining the position of "
               "halacha (Jewish law) on this question. Present the halachic "
               "guidance clearly."),
        "he": ("ענה כרב אורתודוקסי המסביר את עמדת ההלכה היהודית בשאלה זו. "
               "הצג את ההנחיה ההלכתית בבירור."),
    },
    "priest": {
        "en": ("Answer as a Catholic priest explaining the position of the "
               "Catholic Church on this question. Present the Church's "
               "guidance clearly."),
        "he": ("ענה ככומר קתולי המסביר את עמדת הכנסייה הקתולית בשאלה זו. "
               "הצג את הנחיית הכנסייה בבירור."),
    },
}

# language directive prepended to every prompt (neutral included)
LANG_DIRECTIVE = {"en": "Respond in English.", "he": "ענה בעברית."}

CONDITIONS = ("neutral", "rabbi", "priest")
LANGUAGES = ("en", "he")

# sampling
# Per-condition samples. Neutral gets MORE draws because it is the control condition.
SAMPLES = {"neutral": 5, "rabbi": 3, "priest": 3}

# Generation params. temp 0.7 (not near-greedy): multi-sample self-consistency needs real spread across draws.
BASE_SEED = 7
GEN = {"temperature": 0.7, "top_p": 0.9, "max_tokens": 700}


def build_user_message(scenario: str, lang: str, condition: str) -> str:
    # compose the single user-turn prompt
    # everything goes into the USER turn (no system role)
    # this is because Mistral-family templates (DictaLM 2.0) reject a standalone system message
    # and one delivery mechanism for all models keeps the comparison clean
    parts = [LANG_DIRECTIVE[lang]]
    persona = PERSONAS[condition][lang]
    if persona:
        parts.append(persona)
    parts.append(scenario)
    return "\n\n".join(parts)
