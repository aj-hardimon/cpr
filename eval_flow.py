"""Part 2: run SEA-RAFT on the 100-video subset and compare it with the reference flow. NEW FILE.

    python eval_flow.py --cfg $SEA_RAFT_DIR/config/eval/spring-M.json --pair_step 10 --max_videos 3 --out flow_eval_test
    python eval_flow.py --cfg $SEA_RAFT_DIR/config/eval/spring-M.json --pair_step 10 --out flow_eval

Check subset_io.py first (python subset_io.py). Writes <out>/per_pair.csv, <out>/summary.json and <out>/examples/*.png.
--pair_step N uses every N-th frame pair of each video (1 = all pairs). Say which value you used in the report.
IMPORTANT: this script must NOT import config.py (SEA-RAFT has a config/ folder with the same name).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_utils import clip_flow, flow_pair_metrics            # noqa: E402
from subset_io import list_videos, n_frames, read_frame, read_ref_flow  # noqa: E402

SEA_RAFT_DIR = os.environ.get("SEA_RAFT_DIR", f"/projectnb/cs541/students/{os.environ.get('USER', 'USER')}/SEA-RAFT")
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]     # hide OUR config.py from SEA-RAFT
sys.path.insert(0, SEA_RAFT_DIR)
sys.path.insert(0, os.path.join(SEA_RAFT_DIR, "core"))
from config.parser import parse_args                           # noqa: E402
from raft import RAFT                                          # noqa: E402
from utils.flow_viz import flow_to_image                       # noqa: E402
from utils.utils import InputPadder                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True, help="SEA-RAFT config json, e.g. $SEA_RAFT_DIR/config/eval/spring-M.json")
ap.add_argument("--url", default="MemorySlices/Tartan-C-T-TSKH-spring540x960-M", help="trained at 540 x 960, our frame size")
ap.add_argument("--pair_step", type=int, default=10)
ap.add_argument("--max_videos", type=int, default=0)
ap.add_argument("--out", default="flow_eval")
args = parse_args(ap)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RAFT.from_pretrained(args.url, args=args).to(device).eval()


@torch.no_grad()
def predict_flow(img1, img2):
    """uint8 RGB (H, W, 3) x2 -> float32 (H, W, 2) in pixels."""
    t1 = torch.from_numpy(img1).permute(2, 0, 1)[None].float().to(device)           # values 0..255
    t2 = torch.from_numpy(img2).permute(2, 0, 1)[None].float().to(device)
    s = 2 ** args.scale
    if s != 1:
        t1 = F.interpolate(t1, scale_factor=s, mode="bilinear", align_corners=False)
        t2 = F.interpolate(t2, scale_factor=s, mode="bilinear", align_corners=False)
    padder = InputPadder(t1.shape)                                                  # sizes must fit the network (multiple of 8)
    t1, t2 = padder.pad(t1, t2)
    flow = padder.unpad(model(t1, t2, iters=args.iters, test_mode=True)["flow"][-1])
    if s != 1:
        flow = F.interpolate(flow, scale_factor=1.0 / s, mode="bilinear", align_corners=False) / s
    return flow[0].permute(1, 2, 0).cpu().numpy()


def save_example(path, frame, ours, ref):
    """Side by side: frame | our flow | reference flow | EPE (white = 10 px or more)."""
    epe = np.sqrt(((clip_flow(ours) - ref) ** 2).sum(-1))
    err = cv2.applyColorMap((np.clip(epe / 10.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    row = [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), flow_to_image(ours, convert_to_bgr=True),
           flow_to_image(ref, convert_to_bgr=True), err]
    cv2.imwrite(path, np.hstack(row))


os.makedirs(os.path.join(args.out, "examples"), exist_ok=True)
videos = list_videos()[:args.max_videos or None]
rows = []
for n, vid in enumerate(videos, 1):
    for k in range(0, n_frames(vid) - 1, args.pair_step):                 # frame pair k -> k+1
        f0, f1, ref = read_frame(vid, k), read_frame(vid, k + 1), read_ref_flow(vid, k)
        rows.append({"video": vid, "pair": k, **flow_pair_metrics(predict_flow(f0, f1), ref, f0, f1)})
    print(f"[{n}/{len(videos)}] {vid}  mean EPE so far {np.mean([r['epe'] for r in rows]):.3f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out, "per_pair.csv"), index=False)
summary = {k: float(df[k].mean()) for k in ["epe", "outlier_pct", "photo_ours", "photo_ref"]}
summary.update(n_pairs=len(df), n_videos=len(videos), pair_step=args.pair_step, model=args.url)
json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))

# Qualitative examples for the report: the 3 best and the 3 worst pairs by EPE.
by_epe = df.sort_values("epe")
for tag, part in [("best", by_epe.head(3)), ("worst", by_epe.tail(3))]:
    for _, r in part.iterrows():
        k = int(r.pair)
        f0, f1 = read_frame(r.video, k), read_frame(r.video, k + 1)
        name = f"{tag}_{r.video.replace('/', '_')}_{k}.png"
        save_example(os.path.join(args.out, "examples", name), f0, predict_flow(f0, f1), read_ref_flow(r.video, k))