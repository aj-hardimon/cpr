"""Torch side of the data pipeline.

CPU (DataLoader workers):  choose frames -> decode -> resize -> augment      -> uint8 tensor
GPU (train/predict loop):  uint8 -> float -> normalise -> (noise)            -> model input
Sending uint8 to the GPU moves 4x less data than sending float32.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from config import MEAN, STD
from data_utils import clip_indices, eval_starts, get_n_frames, read_frames, train_start, video_file


def build_augment(cfg):
    """Random transforms for ONE clip. The same random values apply to all frames of the clip.
    Input and output: uint8 tensor (T, 3, H, W)."""
    # No speed change (stride jitter) on purpose: e11_slow_frequency IS the speed of the compressions.
    S = cfg.img_size
    return v2.Compose([
        v2.RandomResizedCrop((S, S), scale=(cfg.crop_scale_min, 1.0), antialias=True),  # zoom and shift (camera distance)
        v2.RandomHorizontalFlip(p=0.5),                                                 # mirrored camera
        v2.RandAugment(num_ops=cfg.randaug_ops, magnitude=cfg.randaug_mag),             # rotation, shear, colour, ...
    ])


class CPRDataset(Dataset):
    """One item = one video. Returns a dict:
        rgb        uint8   (K, T, 3, H, W)  K clips of T frames. K = 1 in train mode, cfg.eval_clips otherwise.
        frame_idx  int64   (K, T)           video frame numbers used. Flow/pose caches use the same numbers.
        label      float32 (13,)            0/1 per error. Zeros for test videos (no labels).
        video_id   str
    """

    def __init__(self, df, split, cfg, train, error_cols, modalities=("rgb",)):
        """df: rows of train.csv or test_ids.csv.  split: "train" or "test" (which video folder).
        train: True = random clip + augmentation. False = evenly spaced clips, no augmentation."""
        self.ids = df["video_id"].tolist()
        self.split, self.cfg, self.train, self.modalities = split, cfg, train, tuple(modalities)
        if all(c in df.columns for c in error_cols):
            self.labels = torch.tensor(df[error_cols].to_numpy(), dtype=torch.float32)
        else:
            self.labels = torch.zeros(len(df), len(error_cols))
        self.augment = build_augment(cfg) if train else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cfg, vid = self.cfg, self.ids[i]
        path = video_file(vid, self.split)
        n_frames = get_n_frames(path)

        # 1) Choose the frames. Every modality below uses these same frame numbers.
        if self.train:
            starts = [train_start(n_frames, cfg.num_frames, cfg.stride, float(torch.rand(1)))]
        else:
            starts = eval_starts(n_frames, cfg.num_frames, cfg.stride, cfg.eval_clips)
        frame_idx = np.stack([clip_indices(s, cfg.num_frames, cfg.stride, n_frames) for s in starts])   # (K, T)

        # 2) Load each requested modality.
        item = {"video_id": vid, "label": self.labels[i], "frame_idx": torch.from_numpy(frame_idx)}
        for name in self.modalities:
            item[name] = self._load_rgb(path, frame_idx) if name == "rgb" else self._load_extra(name, vid, frame_idx)
        return item

    def _load_rgb(self, path, frame_idx):
        K, T = frame_idx.shape
        S = self.cfg.img_size
        frames = read_frames(path, frame_idx.reshape(-1), (S, S))                      # (K*T, S, S, 3) uint8 RGB
        clips = torch.from_numpy(frames).view(K, T, S, S, 3).permute(0, 1, 4, 2, 3)    # (K, T, 3, S, S)
        if self.augment is not None:
            clips = torch.stack([self.augment(tv_tensors.Video(c.contiguous())).as_subclass(torch.Tensor)
                                 for c in clips])
        return clips.contiguous()

    def _load_extra(self, name, video_id, frame_idx):
        """Hook for Part 4 ("flow" or "pose"). Plan:
          1. Run the flow/pose model once, offline, on the grid frames 0, stride, 2*stride, ... of each video.
          2. Save one array per video, e.g. cache/<name>/<video_id>.npy, one row per grid frame.
          3. Here: rows = frame_idx // self.cfg.stride; return torch.from_numpy(array[rows]) shaped (K, T, ...).
        Then add `name` to `modalities` and read batch[name] in train.py."""
        raise NotImplementedError(f"modality {name!r} is not implemented yet (see PART1_GUIDE.md, section 9)")


def make_loader(ds, cfg, train):
    """DataLoader. Validation/test batches are smaller because each video carries K clips."""
    bs = cfg.batch_size if train else max(1, cfg.batch_size // 2)
    return DataLoader(
        ds, batch_size=bs, shuffle=train, drop_last=train and len(ds) >= bs,
        num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0 and train,
    )


def to_model_input(rgb, noise_std=0.0):
    """GPU step. rgb: uint8 (B, K, T, 3, H, W)  ->  float32 (B, K, 3, T, H, W), normalised like Kinetics-400.
    X3D wants channels first, then time: (batch, 3, T, H, W). The permute at the end does that."""
    x = rgb.float().div_(255.0)
    mean = torch.tensor(MEAN, device=x.device).view(1, 1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 1, 1, 3, 1, 1)
    x = (x - mean) / std
    if noise_std > 0:                                            # sensor-noise augmentation on ~50% of the videos
        on = (torch.rand(x.shape[0], 1, 1, 1, 1, 1, device=x.device) < 0.5).float()
        x = x + on * noise_std * torch.randn_like(x)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous()
