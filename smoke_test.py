"""Check every stage once, with no training. Run it first in your interactive session:

    python smoke_test.py

Read the output from top to bottom. Each section prints the tensor shapes it handles.
It also writes smoke_aug.png: frames of one clip without and with augmentation (look at it).
"""
import os
import time

import cv2
import numpy as np
import torch

import data_utils
from config import NUM_CLASSES, parse_cfg
from data_utils import load_tables, short_name, split_by_take, video_file
from dataset import CPRDataset, make_loader, to_model_input
from metrics import best_threshold, f1_per_class, macro_f1
from model import count_params, forward_clips, load_backbone, predict_probs, replace_head, set_trainable

N_VAL_VIDEOS = 12   # validation videos used in section 6


def section(title):
    print(f"\n=== {title} " + "=" * max(0, 70 - len(title)))


def main():
    cfg = parse_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    section("1. Environment")
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU (set compute capability 7.5 in OnDemand)")
    print("TORCH_HOME:", os.environ.get("TORCH_HOME", "NOT SET -> weights go to ~/.cache/torch (see README one-time setup)"))
    print("data root :", data_utils.data_file("train.csv").rsplit("/", 1)[0])

    section("2. CSV tables")
    train, test_ids, sample, error_cols = load_tables()
    print(f"train.csv {train.shape} | test_ids.csv {test_ids.shape} | sample_submission.csv {sample.shape}")
    print("train: classes:", train["class_id"].nunique(), "| takes:", train["take"].nunique(), "| views:", sorted(train["view"].unique()))
    print("train: errors per video:", train[error_cols].sum(axis=1).value_counts().to_dict(), "(max 1 in training)")
    tr_df, va_df = split_by_take(train, cfg.val_frac, cfg.seed)
    print(f"split: {len(tr_df)} train / {len(va_df)} val videos | takes shared: {len(set(tr_df['take']) & set(va_df['take']))}")

    section("3. One video -> tensors")
    row = va_df.iloc[0]
    path = video_file(row["video_id"], "train")
    n_frames = data_utils.get_n_frames(path)
    print(f"{row['video_id']} | class {row['class_name']} | {n_frames} frames = {n_frames / 25:.1f} s")
    t0 = time.perf_counter()
    ds_eval = CPRDataset(va_df.iloc[:1], "train", cfg, train=False, error_cols=error_cols)
    item = ds_eval[0]
    print(f"item load time: {time.perf_counter() - t0:.2f} s (decode {cfg.eval_clips} clips)")
    print("rgb       :", tuple(item["rgb"].shape), item["rgb"].dtype, " = (K clips, T frames, 3, H, W)")
    print("frame_idx :", tuple(item["frame_idx"].shape), "first clip uses frames", item["frame_idx"][0].tolist())
    print("label     :", item["label"].tolist(), "-> active:", [short_name(c) for c, v in zip(error_cols, item["label"]) if v])
    x = to_model_input(item["rgb"][None])                      # add a batch dimension of 1
    print("model input:", tuple(x.shape), x.dtype, f"= (B, K, 3, T, H, W) | mean {x.mean():.2f} std {x.std():.2f} (about 0 and 1)")

    section("4. Augmentation (writes smoke_aug.png)")
    ds_train = CPRDataset(va_df.iloc[:1], "train", cfg, train=True, error_cols=error_cols)
    rows = [item["rgb"][0]] + [ds_train[0]["rgb"][0] for _ in range(3)]       # (T,3,H,W): 1 plain + 3 augmented clips
    picks = [0, cfg.num_frames // 3, 2 * cfg.num_frames // 3, cfg.num_frames - 1]
    grid = np.vstack([np.hstack([r[i].permute(1, 2, 0).numpy() for i in picks]) for r in rows])
    cv2.imwrite("smoke_aug.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print("row 1 = no augmentation, rows 2-4 = three random augmentations of the same clip. Columns = 4 frames of the clip.")

    section("5. Model: pretrained forward pass, then the new output layer")
    model = load_backbone(cfg.model_name, pretrained=True).to(device).eval()
    print("head (last block):\n", model.blocks[-1])
    with torch.no_grad():
        out = forward_clips(model, x.to(device))
    print("pretrained output:", tuple(out.shape), "= (B, K, 400 Kinetics classes) | sum over classes:", f"{out[0, 0].sum():.2f}",
          "(about 1 = the pretrained head applies softmax)")
    print("These 400 scores describe Kinetics actions, not CPR errors. They are not useful for our task.")
    replace_head(model, NUM_CLASSES).to(device)
    set_trainable(model, cfg.unfreeze_blocks)
    with torch.no_grad():
        out = forward_clips(model, x.to(device))
    n_train, n_total = count_params(model)
    print("new output:", tuple(out.shape), "= (B, K, 13) | probabilities:", np.round(torch.sigmoid(out[0, 0]).tolist(), 3).tolist())
    print(f"trainable parameters: {n_train:,} of {n_total:,} (unfreeze_blocks={cfg.unfreeze_blocks})")

    section(f"6. Metric on {N_VAL_VIDEOS} validation videos (new, untrained layer)")
    loader = make_loader(CPRDataset(va_df.iloc[:N_VAL_VIDEOS], "train", cfg, train=False, error_cols=error_cols), cfg, train=False)
    t0 = time.perf_counter()
    ids, probs, labels = predict_probs(model, loader, device, use_amp=cfg.amp and device.type == "cuda")
    print(f"predict_probs: {len(ids)} videos in {time.perf_counter() - t0:.1f} s | probs {probs.shape} labels {labels.shape}")
    thr, f1 = best_threshold(probs, labels)
    print(f"macro-F1 at 0.5: {macro_f1(labels, probs >= 0.5):.3f} | best shared threshold {thr:.2f}: {f1:.3f}  (random layer: low is normal)")
    # Self-check of the metric with known answers:
    y = train[error_cols].to_numpy()
    p = y.mean()
    print(f"metric self-check: perfect = {macro_f1(y, y):.3f} (must be 1.000) | "
          f"flag-all = {macro_f1(y, np.ones_like(y)):.3f} (must be {2 * p / (1 + p):.3f})")
    print("per-error F1 shape:", f1_per_class(labels, probs >= thr).shape)
    print("\nAll sections ran. Next step: python train.py --run_name debug --max_videos 48 --epochs 2")


if __name__ == "__main__":
    main()
