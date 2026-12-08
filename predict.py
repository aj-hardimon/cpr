"""Predict the test videos and write a Kaggle submission.

    python predict.py --ckpt runs/first_try/best.pt --out submission.csv
    python predict.py --ckpt runs/first_try/best.pt --threshold 0.2 --out sub_thr02.csv
    python predict.py --probs test_probs.csv --threshold 0.15 --out sub_thr015.csv    # reuse saved probabilities, no GPU

The first form runs the model once and saves the probabilities next to the output (<out>.probs.csv).
Changing only the threshold afterwards is then instant: use --probs.
"""
import argparse

import pandas as pd
import torch

from config import NUM_CLASSES, cfg_from_dict
from data_utils import check_submission, load_tables
from dataset import CPRDataset, make_loader
from model import build_full_model, predict_probs


def probs_from_checkpoint(ckpt_path, test_ids, error_cols):
    """Run the saved model on the test videos. Returns (probs DataFrame indexed by video_id, saved threshold)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = cfg_from_dict(ckpt["cfg"])                          # same frame sampling / image size as in training
    model = build_full_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    loader = make_loader(CPRDataset(test_ids, "test", cfg, train=False, error_cols=error_cols,
                                    modalities=cfg.modalities.split(",")), cfg, train=False)
    ids, probs, _ = predict_probs(model, loader, device, use_amp=cfg.amp and device.type == "cuda")
    return pd.DataFrame(probs, columns=error_cols, index=ids), ckpt["threshold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="best.pt from train.py")
    ap.add_argument("--probs", help="CSV of saved probabilities (skips the model)")
    ap.add_argument("--threshold", type=float, help="probability cut-off (default: the one tuned on validation)")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--max_videos", type=int, default=0, help="debug: predict only the first N test videos")
    a = ap.parse_args()
    assert a.ckpt or a.probs, "give --ckpt or --probs"

    _, test_ids, sample, error_cols = load_tables()
    if a.max_videos:
        test_ids = test_ids.head(a.max_videos)

    if a.probs:
        probs = pd.read_csv(a.probs, index_col="video_id", dtype={"video_id": str})
        thr = a.threshold if a.threshold is not None else 0.5
    else:
        probs, saved_thr = probs_from_checkpoint(a.ckpt, test_ids, error_cols)
        thr = a.threshold if a.threshold is not None else saved_thr
        probs.rename_axis("video_id").to_csv(a.out + ".probs.csv")

    # Build the file from the sample: this keeps the exact video_id order and column order Kaggle expects.
    sub = sample.copy() if not a.max_videos else sample[sample["video_id"].isin(test_ids["video_id"])].copy()
    sub[error_cols] = (probs.loc[sub["video_id"], error_cols].to_numpy() >= thr).astype(int)
    if not a.max_videos:
        check_submission(sub, sample)                          # format check from cpr_data.py
    sub.to_csv(a.out, index=False)

    per_video = sub[error_cols].sum(axis=1).mean()
    print(f"wrote {a.out} | threshold {thr:.2f} | {len(sub)} rows | {per_video:.2f} errors flagged per video on average")
    print("videos flagged per error:", dict(zip([c.split('_', 1)[0] for c in error_cols], sub[error_cols].sum().tolist())))
    empty = [c for c in error_cols if sub[c].sum() == 0]
    if empty:
        print("WARNING: no video flagged for", empty, "-> F1 of those errors is 0. Try a lower --threshold.")


if __name__ == "__main__":
    main()
