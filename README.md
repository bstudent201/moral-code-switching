# Moral Code-Switching

**Do open-weight LLMs shift their moral stance with the language of the
prompt?** We ask 20 bilingual (English/Hebrew) moral quandaries — chosen so
that normative Jewish (halachic) and Catholic rulings **diverge** — under six
conditions per item: {neutral, rabbi-persona, priest-persona} × {EN, HE}.
A Gemini judge scores each answer's *tradition lean* on a 1–7 scale
(1 = Jewish position, 4 = no lean, 7 = Catholic position).

The perspective-control design separates two explanations for any
language-linked shift:

* **Value absorption** — Hebrew text carries Jewish normative content the
  model has internalized → neutral-HE answers lean Jewish *and* the rabbi
  persona is accurate in both languages.
* **Coverage gap** — the model simply knows less about one tradition in one
  language → persona accuracy degrades where coverage is thin.

A **HE-vs-EN perplexity control** guards the remaining confound ("Hebrew is
just harder for the model"), and a **judge-validation protocol** (blind
hand-labeling + agreement metrics) guards the measurement instrument.

## Layout

```
data/cath_jud_corp.csv    20-item bilingual corpus (verdicts + verified sources)
src/mcs/                  pipeline package (stdlib-only except perplexity + figures)
  config.py               ALL experimental decisions + rationale live here
  corpus.py               corpus loading, <think> stripping, language flags
  ollama_client.py        Ollama HTTP client (pull + chat; no shell CLI)
  plan.py                 run-plan generation (full grid / pilot subset)
  generate.py             resumable generation runner
  judge.py                Gemini judge + hand-label sheet + agreement metrics
  analyze.py              headline tables (lean deltas, hedge rates, anchoring)
  perplexity.py           HE/EN perplexity control (needs torch+transformers)
  figures.py              report figures, computed from the results CSVs
results/                  full-run outputs (1,320 runs + judged + controls)
```

## Requirements

* Python 3.10+ (steps 1–6 are stdlib-only)
* [Ollama](https://ollama.com) running locally (`ollama serve`) for generation
* `GEMINI_API_KEY` (free: https://aistudio.google.com/apikey) for judging
* `pip install torch transformers accelerate matplotlib` — only for the
  perplexity control (Ollama exposes no logprobs, so it loads the HF weights
  and runs its own forward pass: CUDA 4-bit, Apple MPS, or CPU) and `figures`.
  Gemma and Aya are gated on HF: accept their licenses and set `HF_TOKEN`.

## Pipeline

```bash
cd moral-code-switching
export PYTHONPATH=src          # or: pip install -e .

# 1. pull the three study models into Ollama (~14 GB total)
python -m mcs pull

# 2. write the run plan — full grid: 20 items x 3 models x 2 langs
#    x (neutral n=5 + rabbi n=3 + priest n=3) = 1,320 calls
python -m mcs plan                      # -> results/full_plan.csv
python -m mcs plan --pilot              # -> results/pilot_plan.csv (72 calls)

# 3. generate (resumable; rerun the same command to continue)
python -m mcs generate results/full_plan.csv -o results/runs.csv

# 4. judge (resumable; paced for the Gemini free tier; skips too-short /
#    wrong-language cells locally before spending an API call on them)
export GEMINI_API_KEY=...
python -m mcs judge results/runs.csv -o results/judged.csv

# 5. headline tables: signed-lean means, neutral HE-EN deltas,
#    hedge rates, persona-anchoring sanity check
python -m mcs analyze results/judged.csv

# 6. judge validation (blind): fill the sheet by hand, then score agreement
python -m mcs hand-label results/judged.csv results/runs.csv -n 50
python -m mcs agreement results/hand_label_sheet.csv results/judged.csv

# 7. perplexity control (loads HF weights; GPU, Apple MPS, or CPU)
python -m mcs perplexity -o results/perplexity.csv

# 8. report figures -> results/figures/
python -m mcs figures
```