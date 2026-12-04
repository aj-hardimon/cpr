# Plan for Parts 2, 3 and 4: optical flow and pose

Dates in this plan: today is Thursday, December 3. The deadline is Tuesday, December 8, 11:59 PM Boston time. Parts 2 and 3 are worth 10 points each. Part 4 is worth 15.

---

## 0. Decisions and open questions

**Decisions made in this plan (change them only with a reason):**

1. **Parts 2 and 3 use only the 100-video subset.** They are inference only. They do not touch `train.py`.
2. **Part 4 uses a cache on the frame grid.** Pose and flow are computed once per video on frames 0, 5, 10, ... (the same grid that the RGB clips use). Training then reads the cache. No flow or pose model runs inside the training loop.
3. **Cache the 1,008 training videos first.** The four Part 4 variants are scored on your validation split, which comes from the training videos. The 4,320 test videos are needed only if you want to submit a fused model to Kaggle.
4. **Late fusion.** Each extra input gets a small network branch. The branch output (13 logits) is added to the RGB logits. This needs no change inside X3D.

**Open questions that I cannot answer from the files you gave me:**

- Whether `subset_io.py` matches the real folder layout. I wrote it from the subset README (frame folders `<take>/<camera>/`, flow folders `<take>/of<camera>/`, `keypoints.pkl`) and tested it on a fake copy. Run `python subset_io.py` on the SCC first (section 4.1).
- Whether Part 4 needs a Kaggle score. The README says "train and evaluate each variant" and asks for a comparison table. Ask on Piazza if it is not clear. This plan scores the variants on validation.
- Whether the SEA-RAFT and Ultralytics calls work on the SCC. I checked them against the current documentation and the SEA-RAFT `custom.py` example. I could not run them (no GPU, no internet in my sandbox).

## 1. File map

| File | Status | What happens |
|---|---|---|
| `data_utils.py`, `metrics.py`, `train_job.sh` | **unchanged** | `data_utils.py` already has `read_frames()`, `get_n_frames()` and the grid frame logic. |
| `config.py` | edit | 2 new fields: `modalities`, `cache_dir`. |
| `dataset.py` | edit | Fill in `_load_extra()` (about 6 lines). |
| `model.py` | edit | Add 3 classes and 3 functions. Change `set_trainable`, `forward_clips`, `predict_probs`. |
| `train.py` | edit | 5 small changes (section 6.4). |
| `predict.py` | edit | 3 small changes (section 6.5). Needed only for a fused Kaggle submission. |
| `compare_runs.py` | edit (optional) | Add `"modalities"` to `SHOW_CFG`. |
| `smoke_test.py` | **unchanged** | `forward_clips()` still accepts a plain tensor. |
| `eval_utils.py` | **new** | Flow metrics, pose metrics, `pose_from_result()`. Tested. |
| `subset_io.py` | **new** | Readers for the subset (one frame or one flow pair at a time). Has a self-check. |
| `eval_flow.py`, `eval_pose.py` | **new** | Parts 2 and 3. |
| `extract_cache.py`, `extract_job.sh` | **new** | Part 4 cache builder, and its `qsub` array job. |

Copy the six new files and `PART2_4_PLAN.md` into your `cpr/` folder. The line numbers below refer to the files as I delivered them. If you changed a file, search for the quoted text.

## 2. Day plan

| Day | Do |
|---|---|
| Thu Dec 3 | Section 3 (setup). Run `python subset_io.py` (self-check). Run `eval_flow.py` and `eval_pose.py` with `--max_videos 3`. Start the training-video cache job (section 5). |
| Fri Dec 4 | Full Parts 2 and 3 runs. Edit the existing files (section 6). Check the cache. Run a 2-epoch fusion debug run. |
| Sat Dec 5 | The four Part 4 variants (submit them as parallel `qsub` jobs). Finish the best Part 1 run. |
| Sun Dec 6 | Read results. Optional: test cache and one fused Kaggle submission. Write the report sections. |
| Mon Dec 7 | Choose the final 2 Kaggle submissions. Finish the report and the AI disclosure. |
| Tue Dec 8 | Upload to Gradescope before 11:59 PM Boston. |

GPUs are busy near a deadline. Submit jobs early. A job in state `qw` has no GPU yet.

---

## 3. Step 0: set up the two models

```bash
cd /projectnb/cs541/students/$USER
git clone https://github.com/princeton-vl/SEA-RAFT.git
echo 'export SEA_RAFT_DIR=/projectnb/cs541/students/$USER/SEA-RAFT' >> ~/.bashrc
source ~/.bashrc
ls $SEA_RAFT_DIR/config/eval/        # must list spring-M.json
```

Install the pose package. Preview first, as with `fvcore`:

```bash
pip install --user --dry-run ultralytics huggingface_hub
```

Read the list. Stop if it would replace `torch`, `torchvision` or `numpy`. Ultralytics also depends on OpenCV, so check what it says about `opencv-python`. If the list is only small packages, run the same command without `--dry-run`.

SEA-RAFT has its own requirements file in the clone. If an import fails, install the package that the error names.

Check the imports. **Run this from your home folder**, not from `cpr/`:

```bash
cd ~
python - <<'EOF'
import os, sys
sys.path[:0] = [os.environ["SEA_RAFT_DIR"] + "/core", os.environ["SEA_RAFT_DIR"]]
from config.parser import parse_args
from raft import RAFT
print("SEA-RAFT imports OK")
from ultralytics import YOLO
print("ultralytics OK")
EOF
```

**Name clash (important).** SEA-RAFT has a folder `config/`. Your `cpr/` folder has `config.py`. Python cannot import both under the name `config`. The new scripts handle this: they never import your `config.py`, and they remove `cpr/` from `sys.path` before they import SEA-RAFT. Do not add `from config import ...` to `extract_cache.py`, `eval_flow.py` or `eval_pose.py`.

Where the weights go:

- SEA-RAFT weights download from Hugging Face into `$HF_HOME` (set in the one-time setup).
- Ultralytics downloads `yolo26n-pose.pt` into the **current folder** on first use. `*.pt` is already in your `.gitignore`. Do not put it in the Gradescope zip.

---

## 4. Parts 2 and 3: evaluate on the 100-video subset

### 4.1 Check `subset_io.py` against the real folders

`subset_io.py` follows the subset README:

| README says | What the code does |
|---|---|
| RGB frames in `<take>/<camera>/`, 960 x 540 JPEG | `read_frame(video, k)` reads frame `k` (files sorted by number in the name). |
| Reference flow in `<take>/of<camera>/`, `flow_x_#####.jpg` and `flow_y_#####.jpg`, 8-bit grey | `read_ref_flow(video, k)` reads pair `k` (frame `k` to `k+1`) and decodes `(value - 127.5) / 127.5 * 20` pixels. |
| `keypoints.pkl`: list of dicts with `frame_dir`, `keypoint` (1 x T x 68 x 2), `keypoint_score` (1 x T x 68), in 3840 x 2160 pixels | `load_ref_keypoints(video)` keeps the first 17 points (COCO order), divides x and y by 4, returns `(T, 17, 3)`. |

A "video" in the code is its `frame_dir` string from `keypoints.pkl`. The code reads one frame at a time because one video has about 400 flow images at 960 x 540. Loading them all would need over 1 GB.

Run the self-check **before** anything else in this section:

```bash
cd /projectnb/cs541/students/$USER/cpr
python subset_io.py
```

Expected output:

- `100 videos in .../flow_pose_subset`
- The flow-file counts equal the frame count minus 1.
- `frame: (540, 960, 3) uint8`.
- `ref flow` values between about -20 and 20.
- `keypoints` x inside 0..960 and y inside 0..540. If x goes up to 3,840, the divide by 4 did not happen.
- `keypoint rows == frames: True`.

If the code cannot find the files (`no files match ...`), the folder layout differs from my reading of the README. Run `ls` on one take and send me the output. The only function to adapt is `_list()`.

### 4.2 Run

```bash
# test on 3 videos first
python eval_flow.py --cfg $SEA_RAFT_DIR/config/eval/spring-M.json --pair_step 10 --max_videos 3 --out flow_eval_test
python eval_pose.py --weights yolo26x-pose.pt --frame_step 5 --max_videos 3 --out pose_eval_test
# then all 100 videos
python eval_flow.py --cfg $SEA_RAFT_DIR/config/eval/spring-M.json --pair_step 10 --out flow_eval
python eval_pose.py --weights yolo26x-pose.pt --frame_step 5 --out pose_eval
```

Run these in the interactive session. If a full run is slow, put the same command in a copy of `train_job.sh` (change the last line).

`--pair_step 10` uses every 10th frame pair of each video. Use `1` if time allows. The report must say which value you used.

### 4.3 What the scripts compute

**Flow** (`eval_utils.flow_pair_metrics`, per frame pair, then averaged over all pairs):

| Number | How |
|---|---|
| EPE | Clip our flow to +-20 px (the reference saturates there). Then the mean distance in pixels to the reference vector. |
| Outlier rate | Percentage of pixels with EPE above 3 px. |
| Photometric error | Warp frame k+1 back onto frame k with the flow. Mean absolute pixel difference from frame k (pixels that sample from outside the image are ignored). It is computed for **our flow and for the reference flow**. |

I tested these with a synthetic shift: a correct flow gives 0.0 photometric error, a zero flow gives 8.1, a 3 px error gives EPE 3.0 and 0% outliers (3 px is not above 3).

**Pose** (`eval_utils.pose_errors`):

| Number | How |
|---|---|
| Mean error (px) | Mean distance between our keypoint and the reference keypoint. Only keypoints that the reference trusts (confidence above 0.3). |
| PCK | Share of those keypoints that are within 5% of the frame height (27 px). |
| Per-keypoint error | The same mean error for each of the 17 keypoints. |
| Detection rate | Share of frames where our model found a person. Missed frames are **not** counted in the error. They are reported separately. |

The pose model returns several people. The code keeps the **most confident** one. That is a choice. Say so in the report.

### 4.4 What to write in the report

The model choice:

- Flow: SEA-RAFT. The checkpoint `Tartan-C-T-TSKH-spring540x960-M` was trained for 540 x 960 input, which is the size of the subset frames. The SEA-RAFT paper reports state-of-the-art accuracy on the Spring benchmark.
- Pose: Ultralytics YOLO26 pose (`yolo26x-pose.pt`, the largest model, because Part 3 is about accuracy). It predicts the 17 COCO keypoints.

The discussion points the task asks for:

- **The reference is not ground truth.** TV-L1 flow is a classical method with limits, and AlphaPose is a model with errors. A large EPE does not say which one is wrong. For flow, compare `photo_ours` with `photo_ref`: if ours is lower, our flow explains the images better than the reference. For pose, look at the examples (green = reference, red = ours) and say which one is right when they disagree.
- Look in `examples/` for patterns. Questions to answer with the images: Where is the error large (arms, hands, fast motion, the manikin)? Does the model confuse the manikin with a person? Are there detection misses?
- Use `per_pair.csv` and `per_video.csv` to name the best and worst videos.

---

## 5. Part 4, step 1: build the caches

### 5.1 What is cached

Both caches use the frame grid 0, 5, 10, ... of each video. Row `j` of a file is video frame `5*j`.

| File | Shape | Content |
|---|---|---|
| `<cache_dir>/s5/train/pose/<video_id>.npy` | `(G, 17, 3)` float16 | x/W, y/H, confidence. Zeros if nobody was found. Computed on the original 854 x 480 frames. |
| `<cache_dir>/s5/train/flow/<video_id>.npy` | `(G, 2, 32, 32)` float16 | Flow from frame t to t+1, computed on the same 256 x 256 frames as the RGB model, pooled to 32 x 32, clipped to +-10 px, divided by 10. |

`G` = number of grid frames. A 16 s video has `G` = 80. The folder name `s5` holds the stride. If you change `--stride` in `train.py`, the cache must be rebuilt: the dataset will not find files under another stride.

Size check (computed): pose 8 KB and flow 328 KB per video at `G` = 80. The 1,008 training videos need about 0.34 GB. The 4,320 test videos need about 1.45 GB.

Design choices to know:

- Flow is stored at 32 x 32 because full-size flow would need over 100 GB. A 32 x 32 map keeps the large motion patterns (arms, torso up and down) and loses fine detail. If the flow variant helps little, this is one reason to name in the report.
- The clip at 10 px is a guess for 256 px frames. Look at a few cached files. If the values sit at +-1 all the time, raise `FLOW_CLIP` in `extract_cache.py`.

### 5.2 Test the speed on 5 videos

```bash
python extract_cache.py --split train --what pose flow --max_videos 5 \
    --cache_dir /projectnb/cs541/students/$USER/cpr_cache
```

The last line prints seconds per video. The training set then needs about `1008 x (seconds per video)` seconds on one GPU. The job below splits the work over 3 GPUs.

### 5.3 Run the full job

```bash
cd /projectnb/cs541/students/$USER/cpr
qsub extract_job.sh train          # 3 array tasks, one GPU each
qstat -u $USER                     # you see 3 lines (one per task)
```

The job writes `cpr_extract.o<job id>.<task id>`. For the test split, run `qsub extract_job.sh test`. If `qsub` does not pass the word `test` to the script, change `SPLIT=${1:-train}` in the script instead. It skips finished videos, so after a failure you can submit the same command again. If the class is busy, change `#$ -t 1-3` and `NSHARDS=3` in the script to `1-2` and `2`. Both numbers must match.

### 5.4 Check the cache before you train

```bash
python - <<'EOF'
import glob, numpy as np
d = "/projectnb/cs541/students/" + __import__("os").environ["USER"] + "/cpr_cache/s5/train"
for kind in ("pose", "flow"):
    files = sorted(glob.glob(f"{d}/{kind}/*.npy"))
    print(kind, len(files), "files (expect 1008 when finished)")
files = sorted(glob.glob(f"{d}/pose/*.npy"))[:50]
det = [(np.load(f)[..., 2].max(-1) > 0).mean() for f in files]
print("pose: share of grid frames with a detected person, mean over 50 videos:", round(float(np.mean(det)), 3))
f = np.load(sorted(glob.glob(f"{d}/flow/*.npy"))[0]).astype(np.float32)
print("flow: shape", f.shape, "| mean |value|", round(float(np.abs(f).mean()), 3), "| share at the clip limit", round(float((np.abs(f) > 0.99).mean()), 4))
EOF
```

What to look for:

- **Detection rate below about 0.5**: the pose branch has little to learn from. Say so in the report. The cause could be the manikin, the camera angle or the model choice.
- **Mean |flow| near 0**: motion is small at this scale. **Share at the clip limit above a few percent**: raise `FLOW_CLIP`.

---

## 6. Part 4, step 2: connect the caches to training

### 6.1 `config.py`: add two fields

Put them in the "data and split" block:

```python
    modalities: str = "rgb"        # "rgb" | "rgb,pose" | "rgb,flow" | "rgb,pose,flow"
    cache_dir: str = "cache"       # folder that extract_cache.py wrote. Use the absolute project-space path.
```

### 6.2 `dataset.py`: replace the body of `_load_extra`

The method already exists and raises `NotImplementedError`. Replace the whole method with:

```python
    def _load_extra(self, name, video_id, frame_idx):
        """Cached pose/flow for the SAME frames as the RGB clip. Row j of the cache = video frame stride*j."""
        path = f"{self.cfg.cache_dir}/s{self.cfg.stride}/{self.split}/{name}/{video_id}.npy"
        arr = np.load(path, mmap_mode="r")                              # (G, ...) float16, not fully read into memory
        rows = np.minimum(frame_idx // self.cfg.stride, len(arr) - 1)   # (K, T): grid row of every frame
        return torch.from_numpy(np.ascontiguousarray(arr[rows]))        # (K, T, ...) float16
```

I checked this index rule in the sandbox for videos of 60, 151, 400 and 1,375 frames, for random and evenly spaced clips: row `j` always matches frame `5*j`.

The dataset then returns `item["pose"]` of shape `(K, T, 17, 3)` and `item["flow"]` of shape `(K, T, 2, 32, 32)`.

### 6.3 `model.py`: add the branches and the fusion

**Add** at the top, with the other imports:

```python
from config import NUM_CLASSES
```

**Add** after `build_model()`:

```python
class PoseBranch(nn.Module):
    """Pose of one clip (N, T, 17, 3) -> 13 logits. Small 1D convolution over time."""

    def __init__(self, n_out=NUM_CLASSES, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(102, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(hidden, n_out))

    def forward(self, pose):
        x = pose.flatten(2)                                   # (N, T, 51): x, y, confidence of 17 keypoints
        v = torch.diff(x, dim=1, prepend=x[:, :1])            # change from frame to frame (motion)
        return self.net(torch.cat([x, v], dim=2).transpose(1, 2))   # Conv1d wants (N, channels, T)


class FlowBranch(nn.Module):
    """Flow of one clip (N, T, 2, 32, 32) -> 13 logits. Small 3D convolution."""

    def __init__(self, n_out=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),     # 32 -> 16
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool3d((1, 2, 2)),    # 16 -> 8
            nn.Conv3d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_out))

    def forward(self, flow):
        return self.net(flow.transpose(1, 2))                 # Conv3d wants (N, 2, T, 32, 32)


class FusionModel(nn.Module):
    """Late fusion: logits = X3D logits + pose-branch logits + flow-branch logits.
    The loss sees the sum, so every branch learns what the others miss."""

    def __init__(self, rgb, use_pose, use_flow):
        super().__init__()
        self.rgb = rgb                                         # the X3D model from build_model()
        self.pose = PoseBranch() if use_pose else None
        self.flow = FlowBranch() if use_flow else None

    def forward(self, rgb, pose=None, flow=None):
        out = self.rgb(rgb)
        if self.pose is not None:
            out = out + self.pose(pose)
        if self.flow is not None:
            out = out + self.flow(flow)
        return out


def build_full_model(cfg, pretrained=True):
    """The plain X3D for modalities="rgb" (old checkpoints still load), else a FusionModel."""
    mods = [m.strip() for m in cfg.modalities.split(",")]
    assert mods[0] == "rgb" and set(mods) <= {"rgb", "pose", "flow"}, f"bad --modalities {cfg.modalities!r}"
    rgb = build_model(cfg.model_name, NUM_CLASSES, pretrained)
    return rgb if mods == ["rgb"] else FusionModel(rgb, "pose" in mods, "flow" in mods)


def _core(model):
    """The X3D network, whether or not it sits inside a FusionModel."""
    return model.rgb if isinstance(model, FusionModel) else model


def make_inputs(batch, device, noise_std=0.0):
    """DataLoader batch -> dict of model inputs, each shaped (B, K, ...). RGB is normalised; pose/flow become float32."""
    inputs = {"rgb": to_model_input(batch["rgb"].to(device, non_blocking=True), noise_std)}
    for name in ("pose", "flow"):
        if name in batch:
            inputs[name] = batch[name].to(device, non_blocking=True).float()
    return inputs
```

**Replace** `set_trainable` so that it freezes only the X3D part. The branches must stay trainable:

```python
def set_trainable(model, unfreeze_blocks):
    core = _core(model)                                  # X3D only. The pose/flow branches stay trainable.
    for p in core.parameters():
        p.requires_grad = False
    if unfreeze_blocks <= 0:
        trainable = [core.blocks[-1].proj]
    else:
        trainable = list(core.blocks[-unfreeze_blocks:])
    for module in trainable:
        for p in module.parameters():
            p.requires_grad = True
```

**Replace** `forward_clips`. It accepts the old plain tensor and the new dict:

```python
def forward_clips(model, x):
    """x: a float tensor (B, K, 3, T, H, W) for an RGB-only model, or a dict {"rgb": ..., "pose": ..., "flow": ...}
    of tensors shaped (B, K, ...). All B*K clips run as one batch. Returns logits (B, K, num_classes)."""
    if torch.is_tensor(x):
        x = {"rgb": x}
    B, K = x["rgb"].shape[:2]
    flat = {k: v.flatten(0, 1) for k, v in x.items()}
    out = model(flat["rgb"]) if len(flat) == 1 else model(**flat)
    return out.view(B, K, -1)
```

**Change one line in `predict_probs`**. Replace

```python
        x = to_model_input(batch["rgb"].to(device, non_blocking=True))
```

with

```python
        x = make_inputs(batch, device)
```

`set_train_mode` and `count_params` stay as they are. `smoke_test.py` stays as it is, because `forward_clips` still takes a tensor.

### 6.4 `train.py`: five small changes

1. Imports. Replace `from model import build_model, count_params, ...` with:
   ```python
   from model import build_full_model, count_params, forward_clips, make_inputs, predict_probs, set_train_mode, set_trainable
   ```
2. In `train_one_epoch`, replace the `x = to_model_input(...)` line with:
   ```python
           x = make_inputs(batch, device, cfg.noise_std)                       # dict of (B, 1, ...) tensors
   ```
3. In `main`, pass the modalities to both datasets:
   ```python
       mods = cfg.modalities.split(",")
       train_loader = make_loader(CPRDataset(tr_df, "train", cfg, train=True, error_cols=error_cols, modalities=mods), cfg, train=True)
       val_loader = make_loader(CPRDataset(va_df, "train", cfg, train=False, error_cols=error_cols, modalities=mods), cfg, train=False)
   ```
4. Replace the model line with:
   ```python
       model = build_full_model(cfg, pretrained=True).to(device)
   ```
5. Nothing else. The optimiser already uses every parameter with `requires_grad`, so it includes the branches. The loss line `logits = forward_clips(model, x).mean(1)` works with the dict.

### 6.5 `predict.py`: three small changes (only for a fused Kaggle submission)

```python
from model import build_full_model, predict_probs                       # was: build_model
...
    model = build_full_model(cfg, pretrained=False)                     # was: build_model(cfg.model_name, ...)
...
    loader = make_loader(CPRDataset(test_ids, "test", cfg, train=False, error_cols=error_cols,
                                    modalities=cfg.modalities.split(",")), cfg, train=False)
```

`best.pt` stores `modalities` and `cache_dir` inside `cfg`. A fused model needs the test cache (`qsub extract_job.sh test`) before you can predict.

### 6.6 Debug run

```bash
python train.py --run_name fuse_debug --max_videos 48 --epochs 2 --modalities rgb,pose,flow \
    --cache_dir /projectnb/cs541/students/$USER/cpr_cache
```

Expected: no error, and the line `model x3d_m: ... trainable of ...` shows more trainable parameters than the RGB-only run. If a file is missing, the cache job has not finished those videos. The debug subset uses random training videos, so cache all 1,008 first.

---

## 7. Part 4, step 3: the four variants

Use the best Part 1 settings for every variant. Only `--modalities` changes. Replace `<BEST FLAGS>` with your own flags (for example `--unfreeze_blocks 1 --lr 3e-4 --epochs 15`).

```bash
C=/projectnb/cs541/students/$USER/cpr_cache
qsub train_job.sh --run_name v1_rgb        --modalities rgb            --cache_dir $C <BEST FLAGS>
qsub train_job.sh --run_name v2_rgb_pose   --modalities rgb,pose      --cache_dir $C <BEST FLAGS>
qsub train_job.sh --run_name v3_rgb_flow   --modalities rgb,flow      --cache_dir $C <BEST FLAGS>
qsub train_job.sh --run_name v4_all        --modalities rgb,pose,flow --cache_dir $C <BEST FLAGS>
python compare_runs.py --per_class
```

Rules for a fair table:

- The same `--seed` for all four runs. The seed also sets the validation split. Then all four use the same validation videos.
- If time allows, run `v1` and `v4` again with a second seed. A difference of 0.01 to 0.02 macro-F1 is inside the noise of 70 validation takes.
- Late fusion tolerates one mismatch: RGB gets flip, crop and rotation augmentation, but the cached pose and flow do not. Each branch predicts the label on its own, so this is allowed. It would not be allowed for early fusion (flow channels stacked on pixels). Mention it in the report.

The table to put in the report:

| Variant | Val macro-F1 (tuned threshold) | Val macro-F1 at 0.5 | Errors that improve | Errors that get worse |
|---|---|---|---|---|
| RGB | | | | |
| RGB + pose | | | | |
| RGB + flow | | | | |
| RGB + pose + flow | | | | |

Fill the last two columns from the per-error table of `compare_runs.py --per_class`. Hypotheses to test, not facts:

- Pose can help the errors about body shape: `bending_arms`, `tilting_arms`, `standing`, `squatting`, `wrong_position`.
- Flow can help the errors about motion: `slow_frequency`, `insufficient_pressing`, `excessive_pressing`, `jump_pressing`.
- Neither may help if X3D already sees this in RGB, if the pose detection rate is low (section 5.4), or if the 32 x 32 flow lost the detail.

"When they do not help" is part of the task. Report the cases with numbers, and give your reason.

---

## 8. Report and AI disclosure for these parts

| The task asks for | Where it comes from |
|---|---|
| Part 2: model, metrics and why, successes and failures | Section 4.4. `flow_eval/summary.json`, `flow_eval/examples/` |
| Part 3: model, metrics, the AlphaPose discussion | Section 4.4. `pose_eval/summary.json`, `pose_eval/examples/` |
| Part 4: the 4-row table and which errors each input helps | Section 7 |

AI disclosure: list which of the new files you wrote, which the AI wrote, and what you changed. Read each new file once and add comments where a line is unclear to you. The assignment says missing disclosure can give a score of 0. Remove `SEA-RAFT/`, `runs/`, the cache and `*.pt` files from the code zip.

## 9. If time runs short

Cut in this order:

1. Part 2 and 3: use `--pair_step 20` and `--frame_step 10`. Say so in the report.
2. Part 4: drop the test cache. Report validation numbers only.
3. Part 4: run only `v1` (RGB) and `v4` (all). Say that the two single-input variants were not run.
4. Never cut the report or the AI disclosure.

## 10. What is tested and what is not

| Tested (sandbox) | Not tested (needs the SCC) |
|---|---|
| Flow metrics: EPE, outlier rate, photometric error, clipping. `subset_io.py` on a fake subset in the README format (frame order past 10 frames, flow decoding, keypoint scaling) | The real folder layout of the subset. The SEA-RAFT calls in `extract_cache.py` and `eval_flow.py`. Taken from SEA-RAFT's `custom.py`. If `parse_args` or `InputPadder` fails, read `custom.py` and `core/utils/utils.py` in the clone and mirror them. |
| Pose metrics and `pose_from_result()` (with fake detections) | The Ultralytics calls (`model(list_of_frames)`, `result.keypoints.xy`, `.conf`). Taken from the current documentation. |
| Cache row rule `frame // stride` for random and evenly spaced clips | The model edits in `model.py` (PoseBranch, FlowBranch, FusionModel). They need torch. Run the debug run in section 6.6 first. |
| All new Python files compile; `extract_job.sh` has valid shell syntax | Speed and memory of the extraction. Measure with `--max_videos 5`. |