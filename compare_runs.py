"""Compare finished runs (reads runs/*/summary.json written by train.py).

    python compare_runs.py                  # one row per run, best first
    python compare_runs.py --per_class      # also F1 of each error per run (find which change helps which error)
    python compare_runs.py --runs_dir runs --sort val_f1_at_0_5
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# Settings shown next to the scores. Add a field name from config.Cfg to see it in the table.
SHOW_CFG = ["unfreeze_blocks", "lr", "batch_size", "epochs", "img_size", "eval_clips", "crop_scale_min", "randaug_mag", "noise_std"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--sort", default="val_f1_tuned")
    ap.add_argument("--per_class", action="store_true")
    a = ap.parse_args()

    rows, per_class = [], {}
    for f in sorted(Path(a.runs_dir).glob("*/summary.json")):
        s = json.loads(f.read_text())
        rows.append({"run": s["run_name"], "best_ep": s["best_epoch"], "val_f1_tuned": round(s["val_f1_tuned"], 3),
                     "val_f1_at_0_5": round(s["val_f1_at_0_5"], 3), "thr": s["threshold"],
                     "trainable": s["trainable_params"], "min": round(s["minutes"], 1),
                     **{k: s["cfg"].get(k) for k in SHOW_CFG}})
        per_class[s["run_name"]] = s["per_class_f1"]
    if not rows:
        raise SystemExit(f"no summary.json found under {a.runs_dir}/*/")

    table = pd.DataFrame(rows).sort_values(a.sort, ascending=False)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(table.to_string(index=False))
    if a.per_class:
        print("\nF1 per error (rows = errors, columns = runs):")
        print(pd.DataFrame(per_class).round(2).to_string())


if __name__ == "__main__":
    main()
