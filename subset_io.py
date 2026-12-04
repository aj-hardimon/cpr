"""Readers for the 100-video report subset (Parts 2 and 3). NEW FILE.

Format (from flow_pose_subset/README.md):
    <take>/<camera>/     RGB frames, 960 x 540 JPEG
    <take>/of<camera>/   reference TV-L1 flow, flow_x_#####.jpg + flow_y_#####.jpg (8-bit grey)
    keypoints.pkl        list of dicts (one per video): frame_dir, total_frames, keypoint (1,T,68,2), keypoint_score (1,T,68)
A "video" in this file is its `frame_dir` string from keypoints.pkl. Frames are read ONE AT A TIME: a 16 s video has
about 400 flow images at 960 x 540, which is far too much to hold in memory at once.

Self-check (run it first):   python subset_io.py
"""
import glob
import os
import pickle
import re
import sys

import cv2
import numpy as np

sys.path.append("/projectnb/cs541/materials/cpr_challenge/starter")
from cpr_data import subset_dir          # noqa: E402   the subset folder; on the SCC it is read in place

SUBSET = subset_dir()
FLOW_LIMIT = 20.0                        # the reference flow saturates at +-20 px
_kp = None                               # keypoints.pkl, loaded once: {frame_dir: dict}
_files = {}                              # (kind, video) -> sorted list of file paths


def _natural(path):
    """Sort key: numbers inside the file name compare as numbers (frame_2 before frame_10)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(path))]


def _keypoints():
    global _kp
    if _kp is None:
        with open(os.path.join(SUBSET, "keypoints.pkl"), "rb") as f:
            _kp = {os.path.normpath(d["frame_dir"]): d for d in pickle.load(f)}
    return _kp


def list_videos():
    """The 100 videos of the subset, as `frame_dir` strings (relative to the subset folder)."""
    return sorted(_keypoints())


def _list(kind, video):
    """Sorted file paths: kind = 'rgb' | 'flow_x' | 'flow_y'."""
    key = (kind, video)
    if key not in _files:
        take, cam = os.path.split(video)
        if kind == "rgb":
            pattern = os.path.join(SUBSET, take, cam, "*.jpg")
        else:
            pattern = os.path.join(SUBSET, take, "of" + cam, f"{kind}_*.jpg")
        _files[key] = sorted(glob.glob(pattern), key=_natural)
        if not _files[key]:
            raise FileNotFoundError(f"no files match {pattern}")
    return _files[key]


def n_frames(video):
    """Number of RGB frames. The video has n_frames - 1 flow pairs."""
    return len(_list("rgb", video))


def read_frame(video, k):
    """Frame k as uint8 RGB (540, 960, 3)."""
    return cv2.cvtColor(cv2.imread(_list("rgb", video)[k]), cv2.COLOR_BGR2RGB)


def read_ref_flow(video, k):
    """Reference flow from frame k to frame k+1: float32 (540, 960, 2) in pixels. Channel 0 = dx (right), 1 = dy (down).
    Decoding rule from the README: pixels = (value - 127.5) / 127.5 * 20."""
    gx = cv2.imread(_list("flow_x", video)[k], cv2.IMREAD_GRAYSCALE).astype(np.float32)
    gy = cv2.imread(_list("flow_y", video)[k], cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return (np.stack([gx, gy], axis=-1) - 127.5) / 127.5 * FLOW_LIMIT


def load_ref_keypoints(video):
    """Reference keypoints: float32 (T, 17, 3) = x, y, confidence in the 960 x 540 frame.
    The pickle stores 68 AlphaPose points in 3840 x 2160 pixels. We keep the first 17 (COCO order) and divide x, y by 4."""
    d = _keypoints()[video]
    xy = d["keypoint"][0][:, :17].astype(np.float32) / 4.0            # (T, 17, 2)
    cf = d["keypoint_score"][0][:, :17].astype(np.float32)            # (T, 17)
    return np.concatenate([xy, cf[..., None]], axis=-1)


if __name__ == "__main__":
    vids = list_videos()
    print(f"{len(vids)} videos in {SUBSET}\nfirst two: {vids[:2]}")
    v = vids[0]
    n = n_frames(v)
    kp = load_ref_keypoints(v)
    print(f"\n{v}: {n} frames | {len(_list('flow_x', v))} flow_x files, {len(_list('flow_y', v))} flow_y files "
          f"(expect {n - 1}) | pickle total_frames {_keypoints()[v]['total_frames']}")
    f = read_frame(v, 0)
    print("frame     :", f.shape, f.dtype, "(expect (540, 960, 3) uint8)")
    fl = read_ref_flow(v, n // 2)
    print("ref flow  :", fl.shape, fl.dtype, f"min {fl.min():.1f} max {fl.max():.1f} mean |flow| {np.abs(fl).mean():.2f} px")
    print("keypoints :", kp.shape, f"x {kp[..., 0].min():.0f}..{kp[..., 0].max():.0f} (expect within 0..960), "
          f"y {kp[..., 1].min():.0f}..{kp[..., 1].max():.0f} (expect within 0..540), conf {kp[..., 2].min():.2f}..{kp[..., 2].max():.2f}")
    print("keypoint rows == frames:", len(kp) == n)
    bad = [v for v in vids if len(_list("rgb", v)) < 2]
    print("videos with fewer than 2 frames:", bad)