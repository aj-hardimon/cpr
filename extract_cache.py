"""Part 4: run pose (YOLO) and optical flow (SEA-RAFT) once, offline, and cache the results. NEW FILE.

    python extract_cache.py --split train --what pose flow --max_videos 5      # speed test on 5 videos
    python extract_cache.py --split train --what pose flow --cache_dir /projectnb/cs541/students/$USER/cpr_cache

Output file:  <cache_dir>/s<stride>/<split>/<pose|flow>/<video_id>.npy   (row j = video frame stride*j)
    pose  (G, 17, 3)      float16   x/W, y/H, confidence of the most confident person (zeros if nobody is found)
    flow  (G, 2, 32, 32)  float16   flow from frame t to t+1, average-pooled to 32 x 32, clipped to +-10 px, divided by 10
G = number of grid frames = frames 0, stride, 2*stride, ... of the video.  Finished files are skipped (safe to re-run).

IMPORTANT: this script must NOT import config.py. SEA-RAFT has a folder named config/, and the two names clash.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_utils import get_n_frames, load_tables, read_frames, video_file   # noqa: E402  (does not import config.py)
from eval_utils import pose_from_result                                      # noqa: E402

import torch                                                                 # noqa: E402
import torch.nn.functional as F                                              # noqa: E402

SEA_RAFT_DIR = os.environ.get("SEA_RAFT_DIR", f"/projectnb/cs541/students/{os.environ.get('USER', 'USER')}/SEA-RAFT")
FLOW_CLIP = 10.0      # pixels at img_size resolution. Motion beyond this is rare for compressions. Tune if needed.

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["train", "test"], required=True)
ap.add_argument("--what", nargs="+", choices=["pose", "flow"], default=["pose", "flow"])
ap.add_argument("--stride", type=int, default=5, help="must equal --stride of train.py")
ap.add_argument("--img_size", type=int, default=256, help="flow is computed on the same squeezed frames as the RGB model")
ap.add_argument("--cache_dir", default="cache")
ap.add_argument("--shard", type=int, default=0, help="this process handles videos shard, shard+n_shards, ...")
ap.add_argument("--n_shards", type=int, default=1)
ap.add_argument("--max_videos", type=int, default=0)
ap.add_argument("--pose_weights", default="yolo26n-pose.pt", help="downloaded on first use (needs internet)")
ap.add_argument("--cfg", default=os.path.join(SEA_RAFT_DIR, "config/eval/spring-M.json"))
ap.add_argument("--url", default="MemorySlices/Tartan-C-T-TSKH-spring540x960-M")
args, _ = ap.parse_known_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------ load the models
if "flow" in args.what:
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != HERE]    # hide OUR config.py from SEA-RAFT
    sys.path.insert(0, SEA_RAFT_DIR)
    sys.path.insert(0, os.path.join(SEA_RAFT_DIR, "core"))
    from config.parser import parse_args          # noqa: E402  SEA-RAFT's own parser (adds iters, scale, ... from --cfg)
    from raft import RAFT                         # noqa: E402
    args = parse_args(ap)
    flow_model = RAFT.from_pretrained(args.url, args=args).to(device).eval()
if "pose" in args.what:
    from ultralytics import YOLO                  # noqa: E402
    pose_model = YOLO(args.pose_weights)


# ------------------------------------------------------------------ the two models
def run_pose(frames_rgb):
    """(N, H, W, 3) uint8 RGB -> (N, 17, 3) float16."""
    out = []
    for i in range(0, len(frames_rgb), 32):
        chunk = [np.ascontiguousarray(f[..., ::-1]) for f in frames_rgb[i:i + 32]]   # Ultralytics wants BGR arrays
        out += [pose_from_result(r) for r in pose_model(chunk, verbose=False)]
    return np.stack(out).astype(np.float16)


@torch.no_grad()
def run_flow(a, b):
    """a, b: (N, S, S, 3) uint8 RGB, frame t and frame t+1. -> (N, 2, 32, 32) float16."""
    s = 2 ** args.scale                                    # SEA-RAFT upsamples its input by 2**scale (see its custom.py)
    out = []
    for i in range(0, len(a), 16):
        i1 = torch.from_numpy(a[i:i + 16]).permute(0, 3, 1, 2).float().to(device)     # pixel values 0..255, as in custom.py
        i2 = torch.from_numpy(b[i:i + 16]).permute(0, 3, 1, 2).float().to(device)
        if s != 1:
            i1 = F.interpolate(i1, scale_factor=s, mode="bilinear", align_corners=False)
            i2 = F.interpolate(i2, scale_factor=s, mode="bilinear", align_corners=False)
        flow = flow_model(i1, i2, iters=args.iters, test_mode=True)["flow"][-1]       # (n, 2, H*s, W*s)
        if s != 1:
            flow = F.interpolate(flow, scale_factor=1.0 / s, mode="bilinear", align_corners=False) / s
        flow = F.adaptive_avg_pool2d(flow, 32).clamp(-FLOW_CLIP, FLOW_CLIP) / FLOW_CLIP
        out.append(flow.half().cpu().numpy())
    return np.concatenate(out)


def out_path(what, vid):
    return os.path.join(args.cache_dir, f"s{args.stride}", args.split, what, f"{vid}.npy")


def save(what, vid, arr):
    path = out_path(what, vid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:                             # write, then rename: a killed job leaves no half file
        np.save(f, arr)
    os.replace(tmp, path)


# ------------------------------------------------------------------ main loop
train, test_ids, _, _ = load_tables()
ids = (train if args.split == "train" else test_ids)["video_id"].tolist()[args.shard::args.n_shards]
if args.max_videos:
    ids = ids[:args.max_videos]
t0 = time.time()
for n, vid in enumerate(ids, 1):
    todo = [w for w in args.what if not os.path.exists(out_path(w, vid))]
    if not todo:
        continue
    path = video_file(vid, args.split)
    n_frames = get_n_frames(path)
    grid = np.arange(0, n_frames, args.stride)             # frames 0, stride, 2*stride, ...
    if "pose" in todo:
        save("pose", vid, run_pose(read_frames(path, grid, (854, 480))))              # native size: no squeeze
    if "flow" in todo:
        S = args.img_size
        both = read_frames(path, np.concatenate([grid, np.minimum(grid + 1, n_frames - 1)]), (S, S))   # one decode pass
        save("flow", vid, run_flow(both[:len(grid)], both[len(grid):]))
    print(f"[{n}/{len(ids)}] {vid}  {len(grid)} grid frames  {(time.time() - t0) / n:.1f} s/video", flush=True)
