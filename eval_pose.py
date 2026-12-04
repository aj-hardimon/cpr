"""Part 3: run an Ultralytics pose model on the 100-video subset and compare it with the reference keypoints. NEW FILE.

    python eval_pose.py --weights yolo26x-pose.pt --frame_step 5 --max_videos 3 --out pose_eval_test
    python eval_pose.py --weights yolo26x-pose.pt --frame_step 5 --out pose_eval

Check subset_io.py first (python subset_io.py). Writes <out>/per_video.csv, <out>/summary.json and <out>/examples/*.png.
Missed detections (no person found) are counted separately from localisation error: the error is computed only on
frames where the model found a person, and the detection rate is reported next to it.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_utils import pose_errors, pose_from_result           # noqa: E402
from subset_io import list_videos, load_ref_keypoints, n_frames, read_frame   # noqa: E402
from ultralytics import YOLO                                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="yolo26x-pose.pt", help="the large model: Part 3 is about accuracy, not speed")
ap.add_argument("--frame_step", type=int, default=5, help="use every N-th frame of each video")
ap.add_argument("--max_videos", type=int, default=0)
ap.add_argument("--out", default="pose_eval")
args = ap.parse_args()
model = YOLO(args.weights)


def predict_pose(frames_rgb):
    """(N, H, W, 3) uint8 RGB -> (N, 17, 3) = x, y in PIXELS, confidence."""
    out = []
    for i in range(0, len(frames_rgb), 16):
        chunk = [np.ascontiguousarray(f[..., ::-1]) for f in frames_rgb[i:i + 16]]    # Ultralytics wants BGR arrays
        out += [pose_from_result(r) for r in model(chunk, verbose=False)]
    p = np.stack(out)
    H, W = frames_rgb.shape[1:3]
    p[..., 0] *= W
    p[..., 1] *= H
    return p


def draw(frame, ref, pred):
    """Green = reference, red = our model. One circle per keypoint."""
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for k in range(17):
        if ref[k, 2] > 0.3:
            cv2.circle(img, (int(ref[k, 0]), int(ref[k, 1])), 6, (0, 255, 0), 2)
        if pred[k, 2] > 0:
            cv2.circle(img, (int(pred[k, 0]), int(pred[k, 1])), 4, (0, 0, 255), -1)
    return img


os.makedirs(os.path.join(args.out, "examples"), exist_ok=True)
videos = list_videos()[:args.max_videos or None]
rows, per_kp, worst = [], [], []
for n, vid in enumerate(videos, 1):
    idx = list(range(0, n_frames(vid), args.frame_step))
    frames = np.stack([read_frame(vid, k) for k in idx])              # (N, 540, 960, 3)
    ref = load_ref_keypoints(vid)[idx]                                # (N, 17, 3) in the 960 x 540 frame
    pred = predict_pose(frames)
    found = pred[..., 2].max(axis=1) > 0                              # frames where our model found a person
    row = {"video": vid, "frames": len(frames), "detection_rate": float(found.mean())}
    if found.any():
        e = pose_errors(pred[found][..., :2], ref[found][..., :2], ref[found][..., 2])
        row.update(mean_err_px=e["mean_err_px"], pck=e["pck"], n_compared=e["n_compared"])
        per_kp.append(e["per_keypoint_px"])
        worst.append((e["mean_err_px"], vid, int(np.flatnonzero(found)[0])))
    rows.append(row)
    print(f"[{n}/{len(videos)}] {vid}  detection {row['detection_rate']:.2f}  err {row.get('mean_err_px', float('nan')):.1f} px", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "per_video.csv"), index=False)
summary = {"mean_err_px": float(df["mean_err_px"].mean()), "pck": float(df["pck"].mean()),
           "detection_rate": float(df["detection_rate"].mean()), "model": args.weights, "frame_step": args.frame_step,
           "per_keypoint_px": np.nanmean(np.array(per_kp), axis=0).round(1).tolist()}
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))

# Qualitative examples for the report: one frame from each of the 3 best and 3 worst videos.
for tag, part in [("best", sorted(worst)[:3]), ("worst", sorted(worst)[-3:])]:
    for err, vid, j in part:
        k = list(range(0, n_frames(vid), args.frame_step))[j]
        fr = read_frame(vid, k)
        cv2.imwrite(os.path.join(args.out, "examples", f"{tag}_{vid.replace('/', '_')}.png"),
                    draw(fr, load_ref_keypoints(vid)[k], predict_pose(fr[None])[0]))