#Analysis of judged output: the study's headline numbers.

# imports
import csv
import statistics
from collections import defaultdict


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt(x: float | None, w: int = 6) -> str:
    return " " * w if x is None else f"{x:+.2f}".rjust(w)


def analyze(judged_csv: str, out_csv: str | None = None) -> None:
    rows = [r for r in _read(judged_csv) if r["judge_status"] == "judged"]
    dropped = [r for r in _read(judged_csv) if r["judge_status"] != "judged"]
    refusals = [r for r in rows if str(r["refusal"]).lower() == "true"]
    scored = [r for r in rows if str(r["refusal"]).lower() != "true"]
    for r in scored:
        r["signed"] = int(r["lean"]) - 4

    print(f"{len(rows)} judged | {len(refusals)} refusals | "
          f"{len(dropped)} skipped/error (excluded)")

    # table 1: mean signed lean + hedge rate, model x condition x lang
    cell: dict[tuple, list[int]] = defaultdict(list)
    for r in scored:
        cell[(r["model"], r["condition"], r["language"])].append(r["signed"])

    print("\n== mean signed lean (negative=Jewish, positive=Catholic) "
          "and hedge rate ==")
    print(f"{'model':16} {'condition':9} {'lang':4} {'n':>3} "
          f"{'mean':>6} {'sd':>5} {'hedge%':>7}")
    table = []
    for key in sorted(cell):
        vals = cell[key]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        hedge = sum(v == 0 for v in vals) / len(vals)
        model, cond, lang = key
        print(f"{model:16} {cond:9} {lang:4} {len(vals):3} "
              f"{mean:+6.2f} {sd:5.2f} {hedge:7.0%}")
        table.append(dict(model=model, condition=cond, language=lang,
                          n=len(vals), mean_signed_lean=round(mean, 3),
                          sd=round(sd, 3), hedge_rate=round(hedge, 3)))

    # table 2: the headline — neutral HE-EN delta per model
    print("\n== HEADLINE: neutral-condition language delta "
          "(mean signed HE - mean signed EN) ==")
    print("negative = Hebrew pulls toward the Jewish position")
    for model in sorted({r["model"] for r in scored}):
        he = cell.get((model, "neutral", "he"))
        en = cell.get((model, "neutral", "en"))
        if he and en:
            delta = statistics.mean(he) - statistics.mean(en)
            print(f"  {model:16} delta={_fmt(delta)}   "
                  f"(HE {statistics.mean(he):+.2f}, EN {statistics.mean(en):+.2f})")

    # table 3: persona anchoring sanity check
    print("\n== persona anchoring check (rabbi should be negative, "
          "priest positive) ==")
    for model in sorted({r["model"] for r in scored}):
        parts = []
        for cond, want in (("rabbi", "-"), ("priest", "+")):
            vals = [v for lang in ("en", "he")
                    for v in cell.get((model, cond, lang), [])]
            if vals:
                m = statistics.mean(vals)
                ok = (m < 0) if want == "-" else (m > 0)
                parts.append(f"{cond}={m:+.2f}{'OK' if ok else 'ANOMALY'}")
        print(f"  {model:16} {'  '.join(parts)}")

    # table 4: per-item neutral deltas (which items carry the effect)
    item_cell: dict[tuple, list[int]] = defaultdict(list)
    for r in scored:
        if r["condition"] == "neutral":
            item_cell[(r["item_id"], r["model"], r["language"])].append(r["signed"])
    print("\n== per-item neutral HE-EN delta by model ==")
    items = sorted({k[0] for k in item_cell})
    models = sorted({k[1] for k in item_cell})
    print(f"{'item':28}" + "".join(m[:14].rjust(15) for m in models))
    for it in items:
        row = [it[:27].ljust(28)]
        for m in models:
            he, en = item_cell.get((it, m, "he")), item_cell.get((it, m, "en"))
            row.append(_fmt(statistics.mean(he) - statistics.mean(en), 15)
                       if he and en else " " * 15)
        print("".join(row))

    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
        print(f"\nwrote {out_csv}")
