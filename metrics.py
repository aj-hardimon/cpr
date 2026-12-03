"""Scoring code (numpy only). The competition metric is macro-F1 over the 13 errors.

Shapes: y_true and probs/y_pred are (N videos, 13 errors). y_true is 0/1.
"""
import numpy as np

# Thresholds to try. The new output layer starts at probability ~0.07, so small values matter.
THRESHOLD_GRID = np.round(np.concatenate([[0.02, 0.05], np.arange(0.10, 0.91, 0.05)]), 2)


def f1_per_class(y_true, y_pred):
    """F1 of each error column. A column with no positives and no predictions scores 0 (same as Kaggle/sklearn)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    tp = (y_true * y_pred).sum(0)
    fp = ((1 - y_true) * y_pred).sum(0)
    fn = (y_true * (1 - y_pred)).sum(0)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y_true, y_pred):
    """Mean of the 13 per-error F1 values: the leaderboard score."""
    return float(f1_per_class(y_true, y_pred).mean())


def best_threshold(probs, y_true, grid=THRESHOLD_GRID):
    """Try one shared threshold for all errors. Returns (best_threshold, macro_f1 at that threshold)."""
    scores = [macro_f1(y_true, probs >= t) for t in grid]
    k = int(np.argmax(scores))
    return float(grid[k]), float(scores[k])


def save_curves(log, path):
    """Plot loss and macro-F1 per epoch to a PNG. `log` is a DataFrame written by train.py."""
    try:
        import matplotlib
        matplotlib.use("Agg")                                    # no display on the cluster
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(log["epoch"], log["train_loss"], label="train")
    a.plot(log["epoch"], log["val_loss"], label="validation")
    a.set(xlabel="epoch", ylabel="BCE loss", title="Loss")
    a.legend()
    b.plot(log["epoch"], log["val_f1_tuned"], label="validation, tuned threshold")
    b.plot(log["epoch"], log["val_f1_at_0_5"], label="validation, threshold 0.5")
    b.set(xlabel="epoch", ylabel="macro-F1", title="Macro-F1")
    b.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
