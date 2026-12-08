"""Settings shared by every script (train.py, predict.py, smoke_test.py).

Every tunable value is one field of `Cfg`. `parse_cfg()` turns each field into a command-line flag:
    python train.py --lr 3e-4 --unfreeze_blocks 1
To add a hyperparameter: add one field to `Cfg`, then read it as `cfg.<name>` anywhere.
"""
import argparse
import dataclasses
from dataclasses import dataclass

NUM_CLASSES = 13                 # the 13 error columns e01..e13 in train.csv
MEAN = (0.45, 0.45, 0.45)        # per-channel mean/std that X3D was pre-trained with (Kinetics-400)
STD = (0.225, 0.225, 0.225)


@dataclass
class Cfg:
    # ---- run bookkeeping -------------------------------------------------------------
    run_name: str = "run"          # output folder: <out_dir>/<run_name>/
    out_dir: str = "runs"
    seed: int = 0
    max_videos: int = 0            # >0: use only ~N training videos (fast debug run)
    log_every: int = 20            # print the training loss every N steps

    # ---- data and split --------------------------------------------------------------
    val_frac: float = 0.2          # fraction of TAKES (not videos) held out for validation
    num_workers: int = 4           # CPU processes that decode video; match "-pe omp" in train_job.sh
    modalities: str = "rgb,pose,flow"
    cache_dir: str = "/projectnb/cs541/students/ajh756/cpr_cache"

    # ---- clip sampling (X3D-M is "16x5": 16 frames, every 5th video frame) -----------
    num_frames: int = 16           # T: frames per clip
    stride: int = 5                # video frames between two sampled frames (25 fps -> 5 fps)
    img_size: int = 256            # every frame is resized to img_size x img_size
    eval_clips: int = 4            # clips per video at validation/test time (averaged)

    # ---- model -----------------------------------------------------------------------
    model_name: str = "x3d_m"      # PyTorchVideo hub name. X3D-S would be: --model_name x3d_s --num_frames 13 --stride 6
    unfreeze_blocks: int = 0       # 0 = train only the new output layer; 1 = whole head; 2 = head + last stage ...

    # ---- optimisation ----------------------------------------------------------------
    epochs: int = 15
    batch_size: int = 12            # videos per step
    lr: float = 1e-3
    weight_decay: float = 1e-4
    amp: bool = True               # mixed precision (fp16) on the GPU

    # ---- augmentation ----------------------------------------------------------------
    crop_scale_min: float = 0.6    # RandomResizedCrop keeps between this fraction and 100% of the frame
    randaug_ops: int = 3           # RandAugment: number of random ops per clip
    randaug_mag: int = 11           # RandAugment: strength (0-30)
    noise_std: float = 0.05        # Gaussian pixel noise (in normalised units), applied to ~50% of clips


def _str2bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def parse_cfg(argv=None):
    """Build a Cfg from the command line. Unknown flags raise an error (typos do not pass silently)."""
    parser = argparse.ArgumentParser(description="CPR Part 1 settings (see config.py)")
    for f in dataclasses.fields(Cfg):
        kind = _str2bool if f.type is bool else f.type
        parser.add_argument(f"--{f.name}", type=kind, default=f.default, help=f"default: {f.default}")
    return Cfg(**vars(parser.parse_args(argv)))


def cfg_from_dict(d):
    """Rebuild a Cfg from a saved dict. Fields that no longer exist in Cfg are ignored."""
    names = {f.name for f in dataclasses.fields(Cfg)}
    return Cfg(**{k: v for k, v in d.items() if k in names})
