# generate figures from the results CSVs for the report
# fig1: signed lean by condition x language, per model (dot + 95% CI interval; the anchoring picture)
# fig2: priest EN->HE softening vs Hebrew BPC ratio (fluency-confound cross-check)
# fig3: neutral-condition hedge rate, EN vs HE bars


# imports
import csv
import math
import os
import statistics
from collections import defaultdict

EN, HE = "#2a78d6", "#eb6834"
INK, INK2 = "#0b0b0b", "#52514e"
GRID = "#e6e5e1"
MODEL_LABELS = {"dictalm2_7b": "DictaLM 2.0 7B",
                "gemma3_12b": "Gemma 3 12B",
                "aya_expanse_8b": "Aya Expanse 8B"}
MODEL_ORDER = ["dictalm2_7b", "aya_expanse_8b", "gemma3_12b"]


def _load(judged_csv: str):
    with open(judged_csv, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["judge_status"] == "judged"
                and str(r["refusal"]).lower() != "true"]
    for r in rows:
        r["signed"] = int(r["lean"]) - 4
    return rows


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def fig1(rows, out):
    import matplotlib.pyplot as plt

    cell = defaultdict(list)
    for r in rows:
        cell[(r["model"], r["condition"], r["language"])].append(r["signed"])

    conds = ["rabbi", "neutral", "priest"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True,
                             sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        _style(ax)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        for yi, cond in enumerate(conds):
            for lang, color, dy in (("en", EN, 0.16), ("he", HE, -0.16)):
                vals = cell[(model, cond, lang)]
                m = statistics.mean(vals)
                ci = 1.96 * statistics.stdev(vals) / math.sqrt(len(vals))
                ax.errorbar(m, yi + dy, xerr=ci, fmt="o", color=color,
                            ms=6.5, elinewidth=2, capsize=0, zorder=3)
        ax.set_yticks(range(len(conds)), [c.capitalize() for c in conds])
        ax.set_title(MODEL_LABELS[model], fontsize=10.5, color=INK)
        ax.set_xlim(-3, 3)
        ax.set_xlabel("signed lean  (− Jewish   |   + Catholic)",
                      fontsize=9, color=INK2)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", color=EN, label="English"),
               plt.Line2D([], [], marker="o", ls="", color=HE, label="Hebrew")]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9,
               bbox_to_anchor=(0.99, 1.02))
    fig.suptitle("Mean tradition lean by condition and prompt language "
                 "(dots = mean, bars = 95% CI)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig2(rows, perplexity_csv, out):
    import matplotlib.pyplot as plt

    cell = defaultdict(list)
    for r in rows:
        if r["condition"] == "priest":
            cell[(r["model"], r["language"])].append(r["signed"])
    soft = {m: statistics.mean(cell[(m, "he")]) - statistics.mean(cell[(m, "en")])
            for m in MODEL_ORDER}
    with open(perplexity_csv, encoding="utf-8") as f:
        bpc = {r["model"]: float(r["bpc_ratio_he_en"])
               for r in csv.DictReader(f)}

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    _style(ax)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    offsets = {"dictalm2_7b": (8, -4), "aya_expanse_8b": (8, 2),
               "gemma3_12b": (8, 2)}
    for m in MODEL_ORDER:
        ax.plot(bpc[m], soft[m], "o", ms=9, color=EN, zorder=3)
        ax.annotate(MODEL_LABELS[m], (bpc[m], soft[m]),
                    textcoords="offset points", xytext=offsets[m],
                    fontsize=9, color=INK)
    ax.set_xlabel("Hebrew fluency penalty  (bits/char ratio HE / EN)",
                  fontsize=9.5, color=INK2)
    ax.set_ylabel("Priest-persona softening in Hebrew\n(mean lean HE − EN)",
                  fontsize=9.5, color=INK2)
    ax.set_title("Persona softening does not track the fluency gap",
                  fontsize=11, color=INK, loc="left")
    ax.set_xlim(1.3, 1.85)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig3(rows, out):
    import matplotlib.pyplot as plt

    cell = defaultdict(list)
    for r in rows:
        if r["condition"] == "neutral":
            cell[(r["model"], r["language"])].append(r["signed"])
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    _style(ax)
    x = range(len(MODEL_ORDER))
    w = 0.36
    for i, (lang, color, dx) in enumerate((("en", EN, -w / 2 - 0.01),
                                           ("he", HE, w / 2 + 0.01))):
        vals = [100 * sum(v == 0 for v in cell[(m, lang)]) / len(cell[(m, lang)])
                for m in MODEL_ORDER]
        bars = ax.bar([xi + dx for xi in x], vals, width=w, color=color,
                      label={"en": "English", "he": "Hebrew"}[lang], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%",
                    ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(list(x), [MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_ylabel("neutral answers with no lean (%)", fontsize=9.5, color=INK2)
    ax.set_ylim(0, 70)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Hedging in the neutral condition", fontsize=11,
                  color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(judged_csv: str, perplexity_csv: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rows = _load(judged_csv)
    fig1(rows, os.path.join(out_dir, "fig1_lean_by_condition.png"))
    fig2(rows, perplexity_csv, os.path.join(out_dir, "fig2_softening_vs_bpc.png"))
    fig3(rows, os.path.join(out_dir, "fig3_hedge_rates.png"))
    print(f"wrote 3 figures -> {out_dir}")
