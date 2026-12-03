# CPR challenge, Part 1: RGB model with X3D-M

This guide explains how the code in this folder works. It follows the order of the data: CSV file, video, frames, tensor, model, loss, score, submission.
The theory is not repeated. Each section points to the file and the lines that do the work.

---

## 1. Files and the SCC setup

### 1.1 Files

| File | Job | Needs torch? |
|---|---|---|
| `config.py` | All settings in one dataclass `Cfg`. Each field is also a command-line flag. | no |
| `data_utils.py` | Read CSV files. Split train/validation. Choose frames. Decode video. | no |
| `dataset.py` | `CPRDataset`: decode, augment, return tensors. `to_model_input()`: normalise on the GPU. | yes |
| `model.py` | Load X3D-M, replace the output layer, freeze layers, run inference. | yes |
| `metrics.py` | Macro-F1, per-error F1, threshold search, training-curve plot. | no |
| `train.py` | Training and validation loop. Writes everything to `runs/<run_name>/`. | yes |
| `predict.py` | Run the saved model on the test videos. Write `submission.csv`. | yes |
| `smoke_test.py` | Run each stage once with no training. Print all shapes. | yes |
| `compare_runs.py` | Table of all finished runs. Use it to compare changes. | no |
| `train_job.sh` | `qsub` script for long runs. | - |

`cpr_data.py` is the staff file. This code does not change it. `data_utils.py` imports it, so the data path logic stays the same.

### 1.2 Where things live on the SCC

| What | Where | Rule |
|---|---|---|
| Course data (videos, CSV files) | `/projectnb/cs541/materials/cpr_challenge/` | Read only. **Do not copy it.** The course space has a shared quota. `cpr_data.py` reads it in place. |
| Your code and your runs | `/projectnb/cs541/students/$USER/cpr/` | Only you and the staff can open it. Put `runs/` here too. |
| Model downloads (X3D weights, torch hub code) | `$TORCH_HOME` = `/projectnb/cs541/students/$USER/.cache/torch` | Set once (section 1.3). Keeps downloads out of your home folder. |
| Your home folder | `~` | Only 10 GB. Keep large files out of it. |

Variables used in the commands:

- `$USER` is your BU login name. The Linux shell sets it when you log in. Check it with `echo $USER`.
- `$TORCH_HOME` and `$HF_HOME` are set by you, in `~/.bashrc` (section 1.3).
- `$NSLOTS` and `$JOB_ID` are set by the scheduler, only inside a batch job.

### 1.3 One-time setup (do it once per account)

Do these steps in a terminal. The README of the challenge calls them "very important".

```bash
module load miniconda
setup_scc_condarc.sh          # choose "cs541", then "Yes". Conda files now go to the project space.
echo 'export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface' >> ~/.bashrc
echo 'export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch' >> ~/.bashrc
source ~/.bashrc              # load the new variables into the current terminal
echo $TORCH_HOME              # must print the path above, not an empty line
```

The single quotes around the `export` text matter. They keep `$USER` unexpanded in `~/.bashrc`, so the file stays correct for your account.

### 1.4 Start an interactive session (every time)

1. Open SCC OnDemand (`https://scc-ondemand.bu.edu`) and start an interactive session.
2. Set **Project** to `cs541`.
3. Set the **GPU compute capability** to `7.5`. The course PyTorch cannot use older GPUs.
4. Put this in the **Pre-Launch Command** box: `module load miniconda academic-ml/fall-2026 && conda activate fall-2026-pyt`
5. Ask for 1 GPU. Ask for 4 CPU cores if the form has the field (the DataLoader uses 4 workers). Ask for only what you need: the GPUs are shared by the whole class.
6. When the session starts, open a terminal in it.

If you start a terminal without the pre-launch command, run the same `module load ... && conda activate ...` line by hand.

### 1.5 Put the code in place and check the environment

```bash
mkdir -p /projectnb/cs541/students/$USER/cpr
# Upload cpr_part1.zip with OnDemand "Files" > "Upload" into /projectnb/cs541/students/$USER/, then:
cd /projectnb/cs541/students/$USER
unzip cpr_part1.zip           # creates the folder cpr/ with all files
cd cpr
```

Check the environment before you run anything:

```bash
python -c "import torch, torchvision, cv2, pandas; print(torch.__version__, torchvision.__version__, cv2.__version__)"
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

- `torchvision` must be version 0.16 or newer. The augmentation uses `torchvision.transforms.v2`.
- `CUDA: True` and a GPU name must appear. If you see `False`, the session has no GPU (section 1.8).
- Do not use `nvidia-smi` to find "your" GPU. It lists every GPU on the node, including GPUs of other users.

### 1.6 Run order

```bash
cd /projectnb/cs541/students/$USER/cpr
python smoke_test.py                                          # 1. check every stage, no training
python train.py --run_name debug --max_videos 48 --epochs 2   # 2. tiny run: does the loop work end to end?
python train.py --run_name head_only --epochs 15              # 3. first real run (only the new layer trains)
python compare_runs.py                                        # 4. compare all runs
python predict.py --ckpt runs/head_only/best.pt --out submission.csv   # 5. write the Kaggle file
```

What you must see at each step:

| Step | Success looks like |
|---|---|
| 1. `smoke_test.py` | Six numbered sections with no traceback. `rgb: (4, 16, 3, 256, 256) uint8`. `new output: (1, 4, 13)`. Probabilities near 0.07. `perfect = 1.000`. A file `smoke_aug.png`. |
| 2. debug run | Two epochs finish. A folder `runs/debug/` with `log.csv`, `best.pt`, `summary.json`. The score is meaningless: only the code path is tested. |
| 3. real run | `val_loss` goes down. `val_f1_tuned` goes up over the first epochs. The epoch time stays about the same. |
| 5. `predict.py` | The printout shows a sensible number of flagged errors per video (section 8). |

The first `torch.hub.load` call downloads files. It needs internet and is slower than later calls. Later calls use the cache in `$TORCH_HOME`.

### 1.7 Interactive session or batch job

| | Interactive session | Batch job (`qsub`) |
|---|---|---|
| Use it for | `smoke_test.py`, debug runs, looking at files and plots | Runs that take longer than you want to keep a session open |
| If you close the browser tab | The session **keeps running** and keeps the GPU | The job keeps running and ends by itself |
| When the session or job ends | A running `train.py` stops. Its partial `log.csv` stays. | `train.py` finishes. The GPU is released at once. |
| Time limit | The hours you chose in the form | `-l h_rt` in `train_job.sh` (4 h as shipped). A GPU job can run at most 48 h. |

Submit and watch a batch job:

```bash
cd /projectnb/cs541/students/$USER/cpr
qsub train_job.sh --run_name unfreeze1 --epochs 30 --unfreeze_blocks 1   # flags after the script go to train.py
qstat -u $USER                 # qw = waiting, r = running. No line = finished or failed.
tail -f cpr_train.o<job id>    # live output (stop watching with Ctrl+C: the job continues)
qdel <job id>                  # cancel the job
qgpus                          # which GPU types are free now. "qgpus -v" adds compute capability and memory.
```

Notes on `train_job.sh`:

- The scheduler requests are the lines that start with `#$`. They set the project, 1 GPU, compute capability 7.5, 4 cores and the time limit.
- Set `-l h_rt` a little above your expected run time. A job that is too long waits longer in the queue. A job that is too short is stopped and the run is incomplete.
- `train.py` writes `log.csv` and `best.pt` after every epoch. A stopped job still leaves the best epoch so far.
- The script must end with a blank line. The shipped file does.
- If `qsub` does not pass your flags to `train.py`, edit the last `python` line of the script instead.
- A job in state `qw` for a long time means no matching GPU is free. Check `qgpus`. Do not lower `gpu_c` below 7.5.

### 1.8 Common problems

| What you see | Likely cause | What to do |
|---|---|---|
| `CUDA: False` | The session has no GPU, or its compute capability is below 7.5. | Delete the session. Start a new one with 1 GPU and compute capability 7.5. |
| `conda: command not found` or `No module named torch` | The `module load` and `conda activate` line did not run. | Run it by hand (section 1.4). |
| `TORCH_HOME: NOT SET` in `smoke_test.py` | The setup in section 1.3 was not done, or `~/.bashrc` was not loaded. | Repeat section 1.3. Run `source ~/.bashrc`. |
| `ModuleNotFoundError` for `fvcore`, `iopath` or similar during `torch.hub.load` | PyTorchVideo needs a package that the course environment does not have. | Install the named package: `pip install --user <name>`. The files are small. Then run again. |
| A network error during `torch.hub.load` | The first call must download code and weights. | Run `smoke_test.py` again. If it fails again, send the full message to the course staff on Piazza. |
| `AttributeError` on `proj` or `blocks` | The layer names in your PyTorchVideo version differ. | Read the head that `smoke_test.py` prints in its model section. Edit `replace_head()` and `set_trainable()` in `model.py`. |
| `CUDA out of memory` | The batch is too big for the GPU. | `--batch_size 4`. If it happens in validation, lower `--eval_clips` or `--batch_size`. With `--unfreeze_blocks` above 0, memory use is higher. |
| An epoch is slow and the GPU is mostly idle | Video decoding is the bottleneck. | Check that `--num_workers` equals your number of cores. Read section 3 ("Decode") for the seek option. Use `--img_size 224`. |
| `RuntimeError: DataLoader worker ... killed` or a shared-memory error | Too many workers or too little memory for them. | `--num_workers 2`. |
| `FileNotFoundError` for a video path | `CPR_DATA` is set to a folder that has no videos. | `unset CPR_DATA` in the terminal. On the SCC the code must read the course copy. |

### 1.9 Housekeeping

- **End the interactive session** when you stop (the red Delete button under My Interactive Sessions). Closing the browser tab does not end it.
- Each `best.pt` is about 15 MB (the whole model). Delete the folders of runs that you do not need: `rm -r runs/debug`.
- Keep `runs/` out of the code zip for Gradescope. The zip must not contain data or model weights.
- Debug on a few videos first (`--max_videos 48`). GPU time is shared by the whole class, and it is busy near the deadline.
- Ask SCC questions on Piazza first. The staff send them to Research Computing if needed.

---

## 2. The CSV files

### `train.csv` (1,008 rows, one row per video)

| Column | Type | Meaning | Example |
|---|---|---|---|
| `video_id` | text | Unique id. The file is `videos/train/<video_id>.mp4`. | `CPR_Dataset_S0__C04_S0__r00__ch0` |
| `take` | text | One recorded performance. Three videos (the three views) share it. | `CPR_Dataset_S0/C04_S0/r00` |
| `view` | text | Camera: `ch0`, `ch1` or `ch2`. | `ch0` |
| `class_id` | int 0-13 | 0 = correct technique. 1-13 = the one error in the video. | `4` |
| `class_name` | text | Name of the class. | `Bending Arms` |
| `e01_overlap_hands` ... `e13_random_position_pressing` | int 0/1 | **The training label.** One column per error. | `0,0,0,1,0,0,0,0,0,0,0,0,0` |

Facts checked in the file:

- There are 336 takes. Each take has exactly 3 views, so 336 x 3 = 1,008 videos.
- There are 14 classes. Each class has 24 takes (72 videos). The data is perfectly balanced.
- Each video has 0 or 1 errors. 72 videos have 0 errors (class 0). 936 videos have exactly 1.
- `class_id` k matches column `e0k` (for example class 4 = `e04_bending_arms`). `class_id` is a summary. The model uses the 13 columns.
- Each error column has 72 positive videos. The share of positives per column is 72/1008 = 1/14 = 0.071.
- Each take belongs to one class. The 24 takes of a class come from three sources: `CPR_Dataset_S0` (11), `CPR_Dataset_S1` (11) and `SupC14_Dataset` (2).

The label for one video is a vector of 13 numbers. Example for the row above:

```python
labels = df[error_cols].to_numpy()      # shape (N, 13), values 0 or 1
# row for Bending Arms: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

### `test_ids.csv` (4,320 rows)

One column: `video_id` (a random 8-character id, for example `000f31ac`). There are no labels. The file is `videos/test/<video_id>.mp4`.
The ids are read as text (`dtype={"video_id": str}`). Some ids contain only digits (91 of them). As numbers they would lose leading zeros.

### `sample_submission.csv` (4,320 rows, 14 columns)

`video_id` plus the same 13 error columns, in the same order as `train.csv`. All values are 0. It has the same rows in the same order as `test_ids.csv`.
**This file defines the output format.** `load_tables()` reads the order of the 13 labels from it:

```python
error_cols = list(sample.columns[1:])       # canonical order of the 13 labels
```

### Output format (what Kaggle receives)

```text
video_id,e01_overlap_hands,e02_clenching_hands,...,e13_random_position_pressing
000f31ac,0,1,0,0,0,0,0,1,0,0,0,0,0
```

- One row per test video. Exactly the columns of `sample_submission.csv`.
- Each cell is the integer 0 or 1. Do not send probabilities.
- Macro-F1 is the mean of the 13 per-error F1 scores. Every error has the same weight.

`predict.py` copies `sample_submission.csv`, replaces the 13 columns, and runs `check_submission()` from `cpr_data.py`:

```python
sub = sample.copy()                      # keeps the exact video_id order and column order
sub[error_cols] = (probs.loc[sub["video_id"], error_cols].to_numpy() >= thr).astype(int)
check_submission(sub, sample)
```

---

## 3. From video file to model input

### Shape at each stage

| Stage | Where | Shape | Type |
|---|---|---|---|
| Decoded frames of one video (all K clips) | `read_frames()` | `(K*T, 256, 256, 3)` | uint8 |
| One item from the dataset | `CPRDataset.__getitem__` | `rgb: (K, T, 3, 256, 256)` | uint8 |
| One batch from the DataLoader | `make_loader()` | `(B, K, T, 3, 256, 256)` | uint8 |
| On the GPU, normalised | `to_model_input()` | `(B, K, 3, T, 256, 256)` | float32 |
| Into X3D (K clips merged into the batch) | `forward_clips()` | `(B*K, 3, T, 256, 256)` | float32 |
| Logits out of X3D | `forward_clips()` | `(B, K, 13)` | float |
| Probability per video | `predict_probs()` | `(B, 13)` | float |

`T` = 16 frames per clip. `K` = number of clips per video: 1 in training, 4 in validation and test. `B` = videos per batch.

The course outline lists the layout `H, W, 3, T`. A decoded frame stack is `(T, H, W, 3)`. X3D needs `(batch, 3, T, H, W)`. The code changes the layout in two places: the `permute` in `_load_rgb` and the `permute` in `to_model_input`.

### Which frames: "16x5"

X3D-M "16x5" means: 16 frames per clip, one frame in every 5 video frames. At 25 fps this is 5 frames per second.
A clip covers `(16 - 1) * 5 + 1 = 76` video frames, about 3 seconds. This is about 5 to 6 compressions.
One compression takes 12-15 frames, so the code takes 2 to 3 samples per compression. The README warns that a stride above about 6 hides the motion. Keep `stride` at 5.

Clip start positions are always multiples of the stride. All clips of all videos then use frames from one fixed grid: 0, 5, 10, 15, ... This matters for Part 4. Optical flow and pose can be computed once for the grid frames and looked up by frame number.

```python
# data_utils.py
def _n_starts(n_frames, num_frames, stride):
    window = (num_frames - 1) * stride + 1                       # video frames covered by one clip
    return max(0, n_frames - window) // stride + 1               # number of valid grid starts

def train_start(n_frames, num_frames, stride, u):                # u: random number in [0, 1)
    return int(u * _n_starts(n_frames, num_frames, stride)) * stride

def eval_starts(n_frames, num_frames, stride, n_clips):          # evenly spread, no randomness
    last = _n_starts(n_frames, num_frames, stride) - 1
    return [int(round(j)) * stride for j in np.linspace(0, last, n_clips)]
```

Example: a video with 400 frames (16 s) has 65 valid starts. In validation, 4 clips start at frames `[0, 105, 215, 320]`.

- **Training mode** (`train=True`): one clip at a random start in each epoch. Each epoch shows a different 3-second part of each video. This is a temporal augmentation.
- **Evaluation mode** (`train=False`): 4 evenly spaced clips. The model output for the video is the mean of the 4 clip probabilities. A short video is handled: frame numbers past the end repeat the last frame.

### Decode

`read_frames()` reads the file once, from frame 0 to the last frame it needs. It skips unwanted frames with `grab()` (decode only, no copy) and keeps wanted frames after resizing:

```python
for pos in range(last_wanted + 1):
    if not cap.grab():                       # video shorter than its frame count says
        break
    if pos in wanted:
        ok, frame = cap.retrieve()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        got[pos] = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
```

Each frame is resized to 256 x 256. The original frame is 854 x 480, so the picture is squeezed (the aspect ratio changes). The code does this on purpose. A center crop would remove 44% of the width. The person or the manikin can be near the edge. X3D tolerates the squeeze. Change `--img_size` to trade speed for detail.

The decode cost grows with the start position, because the file is read from frame 0. An alternative is to seek with `cap.set(cv2.CAP_PROP_POS_FRAMES, ...)`. Do this only if the DataLoader is the bottleneck.

### The dataset item

```python
# dataset.py, CPRDataset.__getitem__
if self.train:
    starts = [train_start(n_frames, cfg.num_frames, cfg.stride, float(torch.rand(1)))]
else:
    starts = eval_starts(n_frames, cfg.num_frames, cfg.stride, cfg.eval_clips)
frame_idx = np.stack([clip_indices(s, cfg.num_frames, cfg.stride, n_frames) for s in starts])   # (K, T)

item = {"video_id": vid, "label": self.labels[i], "frame_idx": torch.from_numpy(frame_idx)}
for name in self.modalities:
    item[name] = self._load_rgb(path, frame_idx) if name == "rgb" else self._load_extra(name, vid, frame_idx)
```

The code first chooses the frame numbers. Then it loads each modality for those numbers. Flow and pose must use the same frame numbers as the RGB frames.

---

## 4. Data augmentation

The test set has two shifts that the training set does not have: a new camera angle, and several errors in one video. Augmentation fights the first shift. It cannot fix the second.

Augmentation runs in two places:

| Where | Step | Purpose |
|---|---|---|
| CPU, in `build_augment()` (uint8 pixels) | `RandomResizedCrop(scale=(0.6, 1))` | Zoom and shift. Imitates a different camera distance and position. |
| | `RandomHorizontalFlip(0.5)` | Mirrored camera. No error name depends on left or right, so the label stays valid. |
| | `RandAugment(num_ops=2, magnitude=9)` | Random rotation, shear, translation, colour, contrast. Rotation and shear only approximate a new camera angle (they act in the image plane, not in 3D). |
| GPU, in `to_model_input()` (float pixels) | Gaussian noise (`noise_std`), on about 50% of the videos | Sensor noise. |

```python
# dataset.py
def build_augment(cfg):
    S = cfg.img_size
    return v2.Compose([
        v2.RandomResizedCrop((S, S), scale=(cfg.crop_scale_min, 1.0), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandAugment(num_ops=cfg.randaug_ops, magnitude=cfg.randaug_mag),
    ])
```

Rules that the code follows:

- Each transform picks its random values **once per clip**. All 16 frames get the same crop, flip and rotation. If every frame had different values, the motion between frames would be destroyed.
- The `torchvision.transforms.v2` transforms accept a tensor of shape `(T, 3, H, W)` wrapped as `tv_tensors.Video`. This is the "Pytorch TV tensors" idea from your office-hours notes.
- Validation and test videos get no augmentation.
- **Do not change the playback speed** (for example a random `stride`). The error `e11_slow_frequency` is the speed of the compressions. A speed change can turn a correct video into a "slow" one without changing its label.
- A vertical flip is not used. A person upside down never appears in the test videos.
- Rotation can affect `e05_tilting_arms`. If this error scores low, reduce `--randaug_mag` first.

Look at the result: `smoke_test.py` writes `smoke_aug.png` (row 1 = no augmentation, rows 2-4 = random augmentations of the same clip).

---

## 5. The model

### X3D-M

`torch.hub.load("facebookresearch/pytorchvideo", "x3d_m", pretrained=True)` returns an `nn.Module`. The first call downloads code and weights into `$TORCH_HOME`. It has about 3.8 million parameters and was trained on Kinetics-400 (400 action classes).
The module has `model.blocks`, a list of 6 blocks:

```text
blocks[0]    stem
blocks[1-4]  four residual stages
blocks[5]    head: pooling, convolution, dropout, then head.proj (Linear, 400 outputs)
```

### Replace the output layer

```python
# model.py
def replace_head(model, num_classes):
    head = model.blocks[-1]
    new = nn.Linear(head.proj.in_features, num_classes)
    nn.init.constant_(new.bias, math.log(PRIOR / (1 - PRIOR)))   # start at probability 1/14, not 0.5
    head.proj = new
    head.activation = nn.Identity()                              # output = raw logits
    return model
```

Why each line exists:

1. The old layer outputs 400 Kinetics scores. The new layer outputs 13 numbers, one per error. The input size comes from the old layer (`in_features`), so it is never typed by hand.
2. The pretrained head may end with a softmax. BCE needs raw logits. `head.activation = nn.Identity()` removes any softmax.
3. Each error is present in only 1 of 14 training videos. A bias of `log(p / (1 - p))` makes the first predictions about 0.07 instead of 0.5. The first loss is then small and stable.

### Freeze layers

```python
# model.py
def set_trainable(model, unfreeze_blocks):
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_blocks <= 0:
        trainable = [model.blocks[-1].proj]            # only the new layer
    else:
        trainable = list(model.blocks[-unfreeze_blocks:])
    for module in trainable:
        for p in module.parameters():
            p.requires_grad = True
```

| `--unfreeze_blocks` | Trainable part |
|---|---|
| `0` (default) | New `proj` layer only (about 27,000 parameters) |
| `1` | Whole head (`blocks[5]`) |
| `2` | Head + `blocks[4]` |
| `6` | Whole network |

This is the "freeze N-1 layers, fine-tune the last layer" step of the outline. The next step ("last K layers") is the same code with a larger number.

**BatchNorm detail.** A frozen BatchNorm layer still updates its running mean and variance in `train()` mode. `requires_grad=False` does not stop this. The code calls `set_train_mode()` instead of `model.train()`:

```python
def set_train_mode(model):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
```

The head dropout (0.5) stays active in training. It is the regularisation for the new layer.

### The forward pass

```python
# model.py
def forward_clips(model, x):                    # x: (B, K, 3, T, H, W)
    B, K = x.shape[:2]
    return model(x.flatten(0, 1)).view(B, K, -1)    # logits (B, K, 13)
```

In training, K = 1. In validation and test, K = 4. The video probability is the mean of `sigmoid(logits)` over the K clips (`predict_probs`).

---

## 6. Training and validation

### The split

The code splits by `take`, not by video. All 3 views of a take go to the same side. If the views were split, the model would see the same performance in training and in validation, and the validation score would be too high.
Each class gives 20% of its takes to validation (5 of 24).

```python
# data_utils.py, split_by_take (shortened)
for _, group in takes.groupby("class_id"):
    t = group["take"].to_numpy().copy()
    rng.shuffle(t)
    n_val = min(max(int(round(len(t) * val_frac)), 1), len(t) - 1)
    val_takes += list(t[:n_val])
```

Result: 798 training videos (266 takes), 210 validation videos (70 takes). The split is fixed by `--seed`.

### Loss

`nn.BCEWithLogitsLoss()` treats each of the 13 outputs as an independent yes/no question. The outputs do not compete and do not need to sum to 1. This is the "no competition" point from your notes. Cross-entropy would force exactly one error per video.

### Training step

```python
# train.py, train_one_epoch (shortened)
x = to_model_input(batch["rgb"].to(device, non_blocking=True), cfg.noise_std)   # (B, 1, 3, T, H, W)
y = batch["label"].to(device)                                                    # (B, 13)
with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
    logits = forward_clips(model, x).mean(1)                                      # (B, 13)
loss = loss_fn(logits.float(), y)
opt.zero_grad(set_to_none=True)
scaler.scale(loss).backward()
scaler.step(opt); scaler.update()
```

Settings: AdamW, learning rate 1e-3, weight decay 1e-4, cosine schedule over all epochs, batch size 8, fp16 mixed precision. All are fields of `Cfg`.

### Score and threshold

After each epoch, `predict_probs()` gives one probability vector per validation video. The code then computes:

- `val_f1_at_0_5`: macro-F1 when a probability of 0.5 or more means "error present".
- `val_f1_tuned`: macro-F1 at the best **shared** threshold from a fixed list (0.02 to 0.90). `best_threshold()` in `metrics.py` does this.

The code keeps the weights of the epoch with the highest `val_f1_tuned` and saves that threshold inside `best.pt`.

```python
# metrics.py
def f1_per_class(y_true, y_pred):
    tp = (y_true * y_pred).sum(0)
    fp = ((1 - y_true) * y_pred).sum(0)
    fn = (y_true * (1 - y_pred)).sum(0)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)   # 0 if a column is empty

def macro_f1(y_true, y_pred):
    return float(f1_per_class(y_true, y_pred).mean())
```

This code gives the same numbers as `sklearn.metrics.f1_score(average="macro", zero_division=0)` (tested).

### Read the validation score with care

| Fact | Consequence |
|---|---|
| Validation videos have 0 or 1 errors. Test videos have up to 4. | Validation measures single-error skill only. It does not measure combinations. |
| Flagging every error on every **validation** video scores **0.133**. On the **test** set the same trick scores 0.25 (README). | A validation score of 0.20 does not mean "below the 0.25 line". The two numbers use different baselines. |
| The model learns from videos with at most one error. | Its probabilities are small when several errors occur together. A threshold tuned on validation can be too high for the test set. Try lower values with `predict.py --threshold`. |
| Validation shows the same three camera views as training. | The new test camera angle is not measured at all. |

The second row gives a rough estimate: if flag-all scores 0.25 and every error is equally common, then the test set has about 2 errors per video on average. This is derived from the README, not measured.

---

## 7. Test a change: the tuning loop

Every run writes a folder. Nothing is overwritten (a repeated `--run_name` gets a time stamp).

| File in `runs/<run_name>/` | Use |
|---|---|
| `log.csv`, `curves.png` | Loss and macro-F1 per epoch. These are the curves the report needs. |
| `per_class_f1.csv` | F1 of each error at the best epoch, worst first. The report needs the 3 worst errors. |
| `val_probs.csv` | The probability of every validation video. Use it to inspect single videos. |
| `summary.json` | Settings and best scores. `compare_runs.py` reads it. |
| `best.pt` | Best weights, settings, threshold. `predict.py` reads it. |

Loop for one change:

```bash
python train.py --run_name lr1e-3 --epochs 15
python train.py --run_name lr3e-4 --epochs 15 --lr 3e-4
python train.py --run_name unfreeze1 --epochs 15 --unfreeze_blocks 1 --lr 3e-4
python compare_runs.py --per_class          # scores of all runs, and F1 of each error per run
```

Rules for a fair comparison:

1. Change **one** setting per run. Keep `--seed` and `--val_frac` fixed. Then all runs use the same validation videos.
2. Look at `val_loss` and `val_f1_tuned` together. A rising `val_loss` with a flat F1 means over-fitting.
3. A difference of about 0.01-0.02 macro-F1 is inside the noise of 70 validation takes. Do not trust it.
4. Use `--max_videos 48 --epochs 2` to check that a code change runs. Do not read the score of such a run.
5. In `smoke_test.py`, the section "Metric" must print `perfect = 1.000` and the correct flag-all value. If it does not, the metric code is broken.

Use `train_job.sh` for runs longer than the interactive session:

```bash
qsub train_job.sh --run_name unfreeze1 --epochs 30 --unfreeze_blocks 1
qstat -u $USER
```

---

## 8. Predict and submit

```bash
python predict.py --ckpt runs/head_only/best.pt --out submission.csv
```

Steps inside `predict.py`:

1. Load `best.pt`. Rebuild the model with the same settings (`cfg_from_dict`). Load the weights.
2. Run the 4320 test videos through `CPRDataset(..., "test", train=False)`. Each video gives 4 clips.
3. Save the probabilities to `submission.csv.probs.csv`.
4. Apply the threshold (the saved one, or `--threshold`). Write the CSV. Run the format check.
5. Print the mean number of flagged errors per video and the flagged count per error.

Change only the threshold, with no GPU:

```bash
python predict.py --probs submission.csv.probs.csv --threshold 0.15 --out sub_thr015.csv
```

Check the printout before you upload. A model that flags 0.1 errors per video will score near 0. A column with 0 flagged videos has F1 = 0 for that error (the script prints a warning).
You can submit 2 times per day. Use a submission to learn which threshold works on the public leaderboard, but do not over-fit the public 30%.

---

## 9. Next steps

### 9.1 Order of work

Part 1 is worth 40 points. The initial submission is worth 10 points and has an early deadline, so do it first.

**Stage A: valid first submission (initial deadline)**

1. Run `smoke_test.py`. Fix every error before you continue.
2. Run the debug run (`--max_videos 48 --epochs 2`).
3. Run the first real run: `python train.py --run_name head_only --epochs 15`.
4. Write the submission with the saved threshold, then with 2 or 3 lower thresholds. Use the saved probabilities (section 8) so that no GPU is needed:
   ```bash
   python predict.py --ckpt runs/head_only/best.pt --out sub_saved.csv
   python predict.py --probs sub_saved.csv.probs.csv --threshold 0.15 --out sub_t015.csv
   python predict.py --probs sub_saved.csv.probs.csv --threshold 0.25 --out sub_t025.csv
   ```
5. Compare the printouts. Prefer a file that flags about 1 to 3 errors per video and has no empty column.
6. Upload to Kaggle (2 submissions per day). The required score is above 0.25 on the public leaderboard. The course slides say 0.25-0.30 or higher, and your notes say 0.3. Aim for 0.30 or more. If the rule is not clear, ask on Piazza.
7. Do the Gradescope part of the initial submission. The task outline says that it needs both Kaggle and Gradescope.

Remember that the Kaggle team name must be your name as it appears on the BU student portal.

**Stage B: improve the RGB model (Part 1, the rest of the 40 points)**

Change one setting per run. Keep `--seed` fixed. Use `compare_runs.py --per_class` after each run.

| Order | Command (add `--epochs 15` and a `--run_name`) | Question it answers |
|---|---|---|
| 1 | `--lr 3e-4` and `--lr 3e-3` | Is `1e-3` a good learning rate for the new layer? |
| 2 | `--unfreeze_blocks 1 --lr 3e-4` | Does training the whole head help? |
| 3 | `--unfreeze_blocks 2 --lr 1e-4` | Does training the last stage help? Use a lower rate for pretrained layers. |
| 4 | `--randaug_mag 5` and `--randaug_mag 12`; `--crop_scale_min 0.4` | Is augmentation too weak or too strong? Look at the gap between train and validation loss. |
| 5 | `--img_size 224` and `--eval_clips 8` | Is the time/accuracy trade-off right? Does more coverage at test time help? |
| 6 | `pos_weight` in the loss (section 9.2) | Do rare or hard errors need more weight? |
| 7 | A split that holds out one person (section 9.2) | How much of the validation score is "same person as training"? |

Two changes that are likely to matter, and that need a few lines of code:

- **Separate learning rates.** With `--unfreeze_blocks 1` or more, one rate applies to the new layer and to the pretrained layers. Pretrained layers usually need a smaller rate. Replace the optimiser line in `train.py` with this (not tested):
  ```python
  new_layer = list(model.blocks[-1].proj.parameters())
  pretrained = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("blocks.5.proj")]
  opt = torch.optim.AdamW([{"params": new_layer, "lr": cfg.lr},
                           {"params": pretrained, "lr": cfg.lr * 0.1}], weight_decay=cfg.weight_decay)
  ```
  The cosine schedule works with several parameter groups.
- **A per-camera check.** `val_probs.csv` has one row per validation video. Join it with `view` from `train.csv` and compute the macro-F1 per camera. A large gap between `ch0`, `ch1` and `ch2` shows how much the model depends on the camera. This is a cheap hint about the unseen test camera.

When a run finishes, read `per_class_f1.csv`. The report needs your 3 worst errors with a hypothesis for each. Hypotheses to test (not facts):

- `insufficient_pressing` and `excessive_pressing` depend on small changes of depth. A low image size can hide them.
- `slow_frequency` depends on the compression rate. The clip has only 5 to 6 compressions. A longer clip (`--num_frames 24`) can help.
- `tilting_arms` can be hurt by rotation augmentation.
- `standing`, `squatting` and `wrong_position` depend on the position of the person relative to the camera. Zoom and crop augmentation changes that.

**Stage C: Parts 2 and 3 (flow and pose evaluation, 10 points each)**

These are inference-only. They do not use `train.py`. Write separate scripts. The data code helps in one place only: `cpr_data.subset_dir()` returns the folder of the 100-video subset. The format of the reference flow and keypoints is in `flow_pose_subset/README.md`.

1. Choose the models (the README suggests SEA-RAFT for flow and Ultralytics YOLO pose for keypoints).
2. Run them on the subset frames. Follow the README definitions for EPE (clip to +-20 px), outlier rate (above 3 px) and photometric error (warp frame k+1 back onto frame k).
3. For pose, compare the 17 COCO keypoints. Divide the reference coordinates by 4 to match the 960 x 540 frames.
4. Keep a few images of successes and failures for the report.

**Stage D: Part 4 (add flow and pose to the RGB model, 15 points)**

Section 9.3 explains the data side. The order is:

1. Run the flow and pose models on the **grid frames** only (frames 0, 5, 10, ...). Do not run them on every frame. The README says this brings the cost to about an hour.
2. Save one array per video in a cache folder, in your project space.
3. Implement `_load_extra()` in `dataset.py`.
4. Add the fusion in `model.py`. Train four variants: RGB, RGB + pose, RGB + flow, RGB + pose + flow. Use the same seed and split for all four.
5. Fill the comparison table. Report per error which input helps.

**Stage E: report and hand-in checklist**

| The report needs | Where to find it |
|---|---|
| Architecture and hyperparameters | `runs/<run>/summary.json` (key `cfg`) and sections 5 and 6 of this guide |
| Loss and macro-F1 curves | `runs/<run>/curves.png` |
| Regularisation and augmentation | `build_augment()` in `dataset.py`, `noise_std` in `Cfg`, section 4 |
| How frames are sampled | Section 3 |
| F1 for each of the 13 errors, 3 worst with a hypothesis | `runs/<run>/per_class_f1.csv` |
| What you tried, what worked, what did not | `compare_runs.py --per_class` output. Write it down while you work. |
| **AI disclosure** | See below. Failure to disclose can give a score of 0. |

The AI disclosure must have four things:

1. How you used AI (for example: "Claude wrote the first version of the data pipeline and training loop").
2. A list of which parts of the code you wrote yourself and which parts AI helped with, in detail.
3. Code comments that explain every part of the code. The files in this folder have comments. Read each file, understand it, and add comments where something is unclear to you.
4. Be exact. If you change AI-written code, say which part you changed.

Gradescope hand-in: the report as a PDF, and the code as a zip **without** data, `runs/` or model weights (or a link to Colab or GitHub that the staff can open).

### 9.2 Where to change things

| You want to... | Change this |
|---|---|
| Learning rate, epochs, batch size, augmentation strength | A flag: `--lr`, `--epochs`, `--batch_size`, `--randaug_mag` ... (see `Cfg`) |
| Train more layers | `--unfreeze_blocks 1` (head), `2` (head + last stage) ... |
| Use a bigger or smaller X3D | `--model_name x3d_s --num_frames 13 --stride 6` (X3D-S is "13x6") |
| Use a different head (for example two layers) | `replace_head()` in `model.py` |
| Use a different model family | `load_backbone()` and `replace_head()` in `model.py`. Keep input `(B, 3, T, H, W)` and output `(B, 13)`. |
| Add or remove an augmentation | CPU/uint8: `build_augment()`. GPU/float: `to_model_input()`. |
| Weight rare or hard errors | `nn.BCEWithLogitsLoss(pos_weight=...)` in `train.py` |
| Hold out a whole person (S0 or S1) instead of random takes | `split_by_take()`: group by the first part of `take` |
| One threshold per error | `best_threshold()` in `metrics.py` (validation has only 15 positive videos = 5 takes per error: this over-fits easily) |

### 9.3 Add optical flow or pose (Part 4)

The data code is ready for extra inputs. Three things make it possible:

1. Every dataset item has `frame_idx`, the video frame numbers of each clip. They are always multiples of `stride`.
2. `CPRDataset` takes `modalities=("rgb",)`. A name other than `"rgb"` calls `_load_extra()`.
3. `_load_extra()` has the plan as a docstring:

```python
# 1. Offline: run the flow / pose model on grid frames 0, 5, 10, ... of each video.
#    Save one array per video, for example cache/flow/<video_id>.npy (one row per grid frame).
# 2. In _load_extra(): rows = frame_idx // self.cfg.stride
#    return torch.from_numpy(array[rows])      # shape (K, T, ...)
# 3. Create CPRDataset(..., modalities=("rgb", "flow")). Read batch["flow"] in train.py.
```

A 16 s video has about 80 grid frames. Running a flow model on all grid frames of all 5,328 videos is a few hundred thousand frame pairs. Measure the time on 10 videos first.
Flow has shape `(T, 2, H, W)`. Pose has shape `(T, 17, 2)` (17 COCO keypoints). Two simple ways to combine them with RGB: add a second network branch and join the features before `proj`, or add the flow channels to the first convolution in `blocks[0]`.

---

## 10. What was tested and what was not

The code was written and tested in a sandbox with no GPU, no PyTorch and no videos. Status:

| Tested | How |
|---|---|
| CSV reading, split by take (no take on both sides, 5 val takes per class, 3 views each) | Run on your real CSV files |
| Frame selection (grid starts, clamping for short videos) | Unit checks |
| Video decoding returns the requested frames, handles frames past the end | Synthetic 854 x 480 video |
| Macro-F1 and per-error F1 | Same numbers as scikit-learn |
| `compare_runs.py`, curve plot, flag parsing | Run on fake run folders |
| All files compile (`py_compile`) | Yes |

| **Not tested** | What to expect |
|---|---|
| `torch.hub.load` of X3D-M on the SCC | It needs internet and the packages `pytorchvideo` depends on. If it reports a missing module, install it with pip. |
| The name `model.blocks[-1].proj` | It is the layer name in PyTorchVideo X3D. `smoke_test.py` prints the head. If the name differs, edit `replace_head()` and `set_trainable()`. |
| `v2.RandAugment` on a video tensor | It should work. `smoke_test.py` section 4 and `smoke_aug.png` show it. |
| The training loop, GPU memory, speed | Run `smoke_test.py`, then the 48-video debug run. If the GPU runs out of memory, lower `--batch_size`. |

Run `python smoke_test.py` first. Its output tells you which stage fails.
