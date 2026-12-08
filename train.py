"""Train X3D-M on the CPR videos (multi-label: 13 error flags per video).

    python train.py --run_name first_try --epochs 10                 # real run
    python train.py --run_name debug --max_videos 48 --epochs 2      # quick check on ~48 videos

Everything a run writes goes to runs/<run_name>/ :
    log.csv            one row per epoch (losses, macro-F1)          curves.png   the same as a plot
    best.pt            weights of the best epoch (+ config, threshold, label names)
    per_class_f1.csv   F1 of each of the 13 errors at the best epoch
    val_probs.csv      predicted probability per validation video at the best epoch
    summary.json       config + best scores (read by compare_runs.py)
"""
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES, parse_cfg
from data_utils import load_tables, short_name, split_by_take, subsample_takes
from dataset import CPRDataset, make_loader, to_model_input
from metrics import best_threshold, f1_per_class, macro_f1, save_curves
from model import build_full_model, count_params, forward_clips, make_inputs, predict_probs, set_train_mode, set_trainable


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, opt, scaler, loss_fn, device, cfg, use_amp):
    """One pass over the training clips. Returns the mean training loss."""
    set_train_mode(model)
    total, seen = 0.0, 0
    for step, batch in enumerate(loader):
        x = x = make_inputs(batch, device, cfg.noise_std)                                # dict of (B, 1, ...) tensors
        y = batch["label"].to(device)                                                    # (B, 13)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = forward_clips(model, x).mean(1)       # train mode has K=1 clip per video -> (B, 13)
        loss = loss_fn(logits.float(), y)                  # BCEWithLogits: one independent yes/no per error
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item() * len(y)
        seen += len(y)
        if step % cfg.log_every == 0:
            print(f"    step {step:4d}/{len(loader)}  loss {loss.item():.4f}", flush=True)
    return total / seen


def main():
    cfg = parse_cfg()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and device.type == "cuda"
    torch.backends.cudnn.benchmark = True                   # input size is fixed, so this is safe and faster

    run_dir = Path(cfg.out_dir) / cfg.run_name
    if run_dir.exists():                                    # never overwrite an old run
        run_dir = Path(f"{run_dir}_{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True)
    print(f"run folder: {run_dir} | device: {device} | amp: {use_amp}")

    # ---- data ----------------------------------------------------------------------------
    train_all, _, _, error_cols = load_tables()
    if cfg.max_videos:
        train_all = subsample_takes(train_all, cfg.max_videos, cfg.seed)
    tr_df, va_df = split_by_take(train_all, cfg.val_frac, cfg.seed)
    val_y = va_df[error_cols].to_numpy()
    print(f"train: {len(tr_df)} videos ({tr_df['take'].nunique()} takes) | "
          f"val: {len(va_df)} videos ({va_df['take'].nunique()} takes)")
    print(f"reference: flagging every error on every val video scores macro-F1 {macro_f1(val_y, np.ones_like(val_y)):.3f}")
    mods = cfg.modalities.split(",")
    train_loader = make_loader(CPRDataset(tr_df, "train", cfg, train=True, error_cols=error_cols, modalities=mods), cfg, train=True)
    val_loader = make_loader(CPRDataset(va_df, "train", cfg, train=False, error_cols=error_cols, modalities=mods), cfg, train=False)

    # ---- model, optimiser, loss -----------------------------------------------------------
    model = build_full_model(cfg, pretrained=True).to(device)
    set_trainable(model, cfg.unfreeze_blocks)
    n_train, n_total = count_params(model)
    print(f"model {cfg.model_name}: {n_train:,} trainable of {n_total:,} parameters (unfreeze_blocks={cfg.unfreeze_blocks})")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.BCEWithLogitsLoss()

    # ---- epochs ---------------------------------------------------------------------------
    rows, best = [], {"f1": -1.0}
    t_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        print(f"epoch {epoch}/{cfg.epochs}  lr {opt.param_groups[0]['lr']:.2e}", flush=True)
        train_loss = train_one_epoch(model, train_loader, opt, scaler, loss_fn, device, cfg, use_amp)
        sched.step()

        ids, probs, labels = predict_probs(model, val_loader, device, use_amp)
        val_loss = F.binary_cross_entropy(torch.from_numpy(probs).clamp(1e-6, 1 - 1e-6), torch.from_numpy(labels)).item()
        f1_at_05 = macro_f1(labels, probs >= 0.5)
        thr, f1_tuned = best_threshold(probs, labels)
        rows.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_f1_at_0_5=f1_at_05,
                         val_f1_tuned=f1_tuned, threshold=thr, seconds=time.time() - t0))
        print(f"  train loss {train_loss:.4f} | val loss {val_loss:.4f} | val macro-F1 {f1_at_05:.3f} @0.5, "
              f"{f1_tuned:.3f} @{thr:.2f} (tuned) | {time.time() - t0:.0f}s", flush=True)

        log = pd.DataFrame(rows)
        log.to_csv(run_dir / "log.csv", index=False)
        save_curves(log, run_dir / "curves.png")

        if f1_tuned > best["f1"]:                           # keep the best epoch (selected on validation macro-F1)
            best = dict(f1=f1_tuned, epoch=epoch, thr=thr, f1_at_05=f1_at_05,
                        per_class=f1_per_class(labels, probs >= thr))
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "threshold": thr,
                        "error_cols": error_cols, "epoch": epoch}, run_dir / "best.pt")
            pd.DataFrame(probs, columns=error_cols).assign(video_id=ids)[["video_id"] + error_cols] \
                .to_csv(run_dir / "val_probs.csv", index=False)

    # ---- final report ---------------------------------------------------------------------
    per_class = pd.DataFrame({"error": [short_name(c) for c in error_cols], "f1": best["per_class"],
                              "val_positives": val_y.sum(0).astype(int)}).sort_values("f1")
    per_class.to_csv(run_dir / "per_class_f1.csv", index=False)
    print(f"\nbest epoch {best['epoch']}: val macro-F1 {best['f1']:.3f} at threshold {best['thr']:.2f}")
    print("3 weakest errors:\n" + per_class.head(3).to_string(index=False))
    summary = dict(run_name=run_dir.name, best_epoch=best["epoch"], val_f1_tuned=best["f1"],
                   val_f1_at_0_5=best["f1_at_05"], threshold=best["thr"], trainable_params=n_train,
                   total_params=n_total, minutes=(time.time() - t_start) / 60,
                   per_class_f1=dict(zip(per_class["error"], map(float, per_class["f1"]))), cfg=asdict(cfg))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
