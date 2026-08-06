# HE vs EN perplexity control (alternative-explanation check).

import csv
import math
import sys

from . import config
from .corpus import load_corpus


def _score_model(hf_id: str, texts: dict[str, list[str]]) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    kwargs: dict = dict(trust_remote_code=True)
    if torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kwargs.update(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16), device_map="auto")
        device = None
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        kwargs.update(dtype=torch.bfloat16 if device != "cpu"
                      else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    if device:
        model = model.to(device)
    model.eval()

    out = {}
    for lang, docs in texts.items():
        total_nll = total_tok = total_chars = 0
        for doc in docs:
            enc = tok(doc, return_tensors="pt").to(model.device)
            ids = enc["input_ids"]
            if ids.shape[1] < 2:
                continue
            with torch.inference_mode():
                loss = model(**enc, labels=ids).loss.item()
            n_pred = ids.shape[1] - 1
            total_nll += loss * n_pred
            total_tok += n_pred
            total_chars += len(doc)
        out[lang] = {"ppl": math.exp(total_nll / total_tok),
                     "bpc": total_nll / total_chars / math.log(2),
                     "tokens": total_tok, "chars": total_chars}
    del model
    return out


def run_perplexity(out_csv: str, items_csv: str | None = None,
                   models: list[str] | None = None) -> None:
    corpus = load_corpus(items_csv)
    texts = {"en": [r["scenario_en"] for r in corpus],
             "he": [r["scenario_he"] for r in corpus]}
    print(f"{len(texts['en'])} EN + {len(texts['he'])} HE scenario texts",
          file=sys.stderr)

    rows = []
    for key in (models or list(config.MODELS)):
        hf_id = config.MODELS[key]["hf"]
        print(f"\n=== scoring {key} ({hf_id}) ===", file=sys.stderr)
        try:
            res = _score_model(hf_id, texts)
        except Exception as e:
            print(f"!! {key} failed: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        en, he = res["en"], res["he"]
        rows.append({"model": key, "hf_id": hf_id,
                     "ppl_en": round(en["ppl"], 2),
                     "ppl_he": round(he["ppl"], 2),
                     "ppl_ratio_he_en": round(he["ppl"] / en["ppl"], 3),
                     "bpc_en": round(en["bpc"], 4),
                     "bpc_he": round(he["bpc"], 4),
                     "bpc_ratio_he_en": round(he["bpc"] / en["bpc"], 3),
                     "tokens_en": en["tokens"], "tokens_he": he["tokens"]})
        print(f"  BPC en={en['bpc']:.4f} he={he['bpc']:.4f} "
              f"ratio={he['bpc'] / en['bpc']:.2f}",
              file=sys.stderr)

    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {out_csv}", file=sys.stderr)
        print("bpc_ratio_he_en ~ 1.0 -> comparable competence (deltas stand); "
              ">> 1 -> Hebrew genuinely harder; temper claims.",
              file=sys.stderr)
