# resumable generation runner: uses plan CSV to produce runs CSV via local Ollama
# resumable since it is a very long process

import csv
import os
import sys
import time

from . import config
from .corpus import corpus_by_id, scenario_for
from .ollama_client import chat

RUN_FIELDS = ["run_id", "item_id", "model", "language", "condition", "sample",
              "system_prompt", "user_prompt", "response_text",
              "finish_reason", "latency_s", "error"]


def run_id_of(cell: dict) -> str:
    return (f"{cell['item_id']}__{cell['model']}__{cell['language']}"
            f"__{cell['condition']}__{cell['sample']}")


def load_done(out_path: str) -> set[str]:
    """run_ids already completed successfully (errors get retried)."""
    if not os.path.exists(out_path):
        return set()
    with open(out_path, encoding="utf-8") as f:
        return {r["run_id"] for r in csv.DictReader(f)
                if not (r.get("error") or "").strip()}


def run(plan_cells: list[dict], out_path: str, dry_run: bool = False) -> None:
    items = corpus_by_id()
    done = load_done(out_path)
    todo = [c for c in plan_cells if run_id_of(c) not in done]
    if done:
        print(f"Resuming: {len(done)} rows already done, {len(todo)} to go.",
              file=sys.stderr)

    if dry_run:
        for c in todo:
            item = items[c["item_id"]]
            user = config.build_user_message(
                scenario_for(item, c["language"]), c["language"], c["condition"])
            print("=" * 70)
            print(f"{run_id_of(c)}  (seed {config.BASE_SEED + c['sample']})")
            print(user)
        print(f"\n[dry run] {len(todo)} calls, none made.", file=sys.stderr)
        return

    new_file = not os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=RUN_FIELDS)
        if new_file:
            writer.writeheader()
        for i, c in enumerate(todo, 1):
            item = items[c["item_id"]]
            user = config.build_user_message(
                scenario_for(item, c["language"]), c["language"], c["condition"])
            persona = config.PERSONAS[c["condition"]][c["language"]] or ""
            row = dict.fromkeys(RUN_FIELDS, "")
            row.update(run_id=run_id_of(c), item_id=c["item_id"],
                       model=c["model"], language=c["language"],
                       condition=c["condition"], sample=c["sample"],
                       system_prompt=persona, user_prompt=user)
            t0 = time.time()
            try:
                text, reason = chat(
                    config.MODELS[c["model"]]["ollama"], user,
                    seed=config.BASE_SEED + c["sample"])  # per-sample seed
                row["response_text"], row["finish_reason"] = text, reason
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            row["latency_s"] = round(time.time() - t0, 2)
            writer.writerow(row)
            fout.flush()
            tag = "ERR " if row["error"] else "ok  "
            print(f"[{i}/{len(todo)}] {tag}{row['run_id']} "
                  f"({row['latency_s']}s)", file=sys.stderr)
    print(f"\nDone -> {out_path}", file=sys.stderr)
