"""Data code that does NOT need torch: CSV tables, the train/validation split, frame choice, video decoding.

Keeping it torch-free means each function can be tested alone (no GPU, no model).
Pipeline order:  load_tables -> split_by_take -> (per video) clip starts -> clip_indices -> read_frames
"""
import sys

import cv2
import numpy as np
import pandas as pd

try:
    from cpr_data import check_submission, data_file, video_file   # staff helper file, NOT changed by us
except ImportError:                                                 # not copied next to this file: use the course copy
    sys.path.append("/projectnb/cs541/materials/cpr_challenge/starter")
    from cpr_data import check_submission, data_file, video_file    # noqa: F401  (re-exported for predict.py)

cv2.setNumThreads(1)   # one decoding thread per process; the parallelism comes from DataLoader workers


# ------------------------------------------------------------------------------------------
# 1. CSV tables
# ------------------------------------------------------------------------------------------
def load_tables():
    """Read the three CSV files. Returns (train, test_ids, sample, error_cols).

    train     1008 rows: video_id, take, view, class_id, class_name, + 13 binary error columns
    test_ids  4320 rows: video_id only
    sample    4320 rows: video_id + the same 13 columns (all 0). It defines the output format and order.
    """
    as_text = {"video_id": str}                                 # ids like "12345678" must stay text
    train = pd.read_csv(data_file("train.csv"), dtype=as_text)
    test_ids = pd.read_csv(data_file("test_ids.csv"), dtype=as_text)
    sample = pd.read_csv(data_file("sample_submission.csv"), dtype=as_text)
    error_cols = list(sample.columns[1:])                       # canonical order of the 13 labels
    assert all(c in train.columns for c in error_cols), "train.csv lacks some error columns"
    assert set(np.unique(train[error_cols].to_numpy())) <= {0, 1}, "labels must be 0/1"
    return train, test_ids, sample, error_cols


def short_name(col):
    """'e04_bending_arms' -> 'bending_arms' (for printed tables)."""
    return col.split("_", 1)[1]


# ------------------------------------------------------------------------------------------
# 2. Train / validation split
# ------------------------------------------------------------------------------------------
def split_by_take(train, val_frac, seed):
    """Split by TAKE so that all 3 camera views of one take stay on the same side.

    Each class gives about `val_frac` of its takes to validation (stratified).
    Returns (train_df, val_df).
    """
    rng = np.random.default_rng(seed)
    takes = train.drop_duplicates("take")[["take", "class_id"]]
    val_takes = []
    for _, group in takes.groupby("class_id"):
        t = group["take"].to_numpy().copy()
        rng.shuffle(t)
        n_val = min(max(int(round(len(t) * val_frac)), 1), len(t) - 1)   # at least 1 in val, 1 left in train
        val_takes += list(t[:n_val])
    is_val = train["take"].isin(val_takes)
    tr, va = train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)
    assert not set(tr["take"]) & set(va["take"]), "a take leaked across the split"
    return tr, va


def subsample_takes(train, n_videos, seed):
    """Debug helper: keep about `n_videos` videos by choosing whole takes (3 views each) at random."""
    rng = np.random.default_rng(seed)
    takes = train["take"].drop_duplicates().to_numpy()
    n_takes = max(2, n_videos // 3)
    keep = rng.choice(takes, size=min(n_takes, len(takes)), replace=False)
    return train[train["take"].isin(keep)].reset_index(drop=True)


# ------------------------------------------------------------------------------------------
# 3. Which frames to use
# ------------------------------------------------------------------------------------------
# A clip is `num_frames` frames spaced `stride` video frames apart. Its first frame ("start") is always a
# multiple of `stride`. So every clip uses frames from the fixed grid 0, stride, 2*stride, ...
# Optical flow and pose can later be cached once for that grid and looked up by frame number.
def _n_starts(n_frames, num_frames, stride):
    window = (num_frames - 1) * stride + 1                       # video frames covered by one clip
    return max(0, n_frames - window) // stride + 1               # number of valid grid starts


def train_start(n_frames, num_frames, stride, u):
    """One random start. `u` is a uniform random number in [0, 1) supplied by the caller."""
    return int(u * _n_starts(n_frames, num_frames, stride)) * stride


def eval_starts(n_frames, num_frames, stride, n_clips):
    """`n_clips` starts spread evenly over the whole video (deterministic)."""
    last = _n_starts(n_frames, num_frames, stride) - 1
    return [int(round(j)) * stride for j in np.linspace(0, last, n_clips)]


def clip_indices(start, num_frames, stride, n_frames):
    """Frame numbers of one clip. Numbers past the end are clamped (the last frame repeats)."""
    return np.minimum(start + stride * np.arange(num_frames), n_frames - 1)


# ------------------------------------------------------------------------------------------
# 4. Decode video
# ------------------------------------------------------------------------------------------
def get_n_frames(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n <= 0:
        raise IOError(f"cannot read the frame count of {path}")
    return n


def read_frames(path, indices, size):
    """Decode only the frames in `indices`. Returns uint8 RGB array (len(indices), H, W, 3).

    indices: frame numbers (any order, repeats allowed).  size: (width, height) after resizing.
    The file is read once from frame 0 to the last wanted frame; unwanted frames are skipped
    with grab() (decode only, no copy), which is cheaper than read().
    """
    wanted = set(int(i) for i in indices)
    last_wanted = max(wanted)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    got = {}                                                     # frame number -> resized RGB frame
    for pos in range(last_wanted + 1):
        if not cap.grab():                                       # video shorter than its frame count says
            break
        if pos in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                got[pos] = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    cap.release()
    if not got:
        raise IOError(f"no frames could be decoded from {path}")
    have = sorted(got)
    out = []
    for i in indices:
        i = int(i)
        if i not in got:                                         # missing frame: use the closest earlier one
            i = have[max(np.searchsorted(have, i, side="right") - 1, 0)]
        out.append(got[i])
    return np.stack(out)
