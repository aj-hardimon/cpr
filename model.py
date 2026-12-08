"""Model code: pretrained X3D + new 13-output layer, freezing, and the inference helper.

X3D (PyTorchVideo) is an nn.Module with `model.blocks`, a list of 6 blocks:
    blocks[0]   stem
    blocks[1-4] four residual stages
    blocks[5]   head (pooling, conv, dropout) that ends in `head.proj`, a Linear layer with 400 outputs
Input shape: (batch, 3, T, H, W).  Output shape: (batch, num_classes).
"""
import math

import torch
import torch.nn as nn

from dataset import to_model_input
from config import NUM_CLASSES

PRIOR = 1 / 14   # share of training videos that show a given error (72 of 1008)


def load_backbone(model_name, pretrained=True):
    """Load X3D from the PyTorchVideo model zoo with Kinetics-400 weights. Output layer still has 400 classes.
    The first call downloads code + weights into $TORCH_HOME (needs internet). Later calls use the cache."""
    try:
        return torch.hub.load("facebookresearch/pytorchvideo", model_name, pretrained=pretrained, trust_repo=True)
    except ModuleNotFoundError as e:
        raise SystemExit(f"A package that pytorchvideo needs is missing: {e}. Install it with pip, then run again.")


def replace_head(model, num_classes):
    """Swap the 400-way Kinetics output layer for a new `num_classes`-way layer (random weights, trainable)."""
    head = model.blocks[-1]
    new = nn.Linear(head.proj.in_features, num_classes)
    # Start every output at probability PRIOR (~0.07) instead of 0.5. Most videos have no given error,
    # so this gives a stable first loss (same idea as the RetinaNet "prior" bias).
    nn.init.constant_(new.bias, math.log(PRIOR / (1 - PRIOR)))
    head.proj = new
    head.activation = nn.Identity()    # output must be raw logits: BCEWithLogitsLoss applies the sigmoid itself
    return model


def build_model(model_name, num_classes, pretrained=True):
    return replace_head(load_backbone(model_name, pretrained), num_classes)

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
# ------------------------------------------------------------------------------------------
# Freezing
# ------------------------------------------------------------------------------------------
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


def set_train_mode(model):
    """Call this instead of model.train(). A frozen BatchNorm layer would still update its running
    mean/variance in train mode (requires_grad=False does not stop that). So put those layers back in eval()."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def count_params(model):
    """Returns (trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# ------------------------------------------------------------------------------------------
# Forward helpers
# ------------------------------------------------------------------------------------------
def forward_clips(model, x):
    """x: a float tensor (B, K, 3, T, H, W) for an RGB-only model, or a dict {"rgb": ..., "pose": ..., "flow": ...}
    of tensors shaped (B, K, ...). All B*K clips run as one batch. Returns logits (B, K, num_classes)."""
    if torch.is_tensor(x):
        x = {"rgb": x}
    B, K = x["rgb"].shape[:2]
    flat = {k: v.flatten(0, 1) for k, v in x.items()}
    out = model(flat["rgb"]) if len(flat) == 1 else model(**flat)
    return out.view(B, K, -1)


@torch.no_grad()
def predict_probs(model, loader, device, use_amp):
    """Run a loader through the model. Returns (video_ids, probs[N, 13], labels[N, 13]).
    probs = sigmoid(logits), averaged over the K clips of each video."""
    model.eval()
    ids, probs, labels = [], [], []
    for batch in loader:
        x = x = make_inputs(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = forward_clips(model, x)                                   # (B, K, 13)
        probs.append(torch.sigmoid(logits.float()).mean(1).cpu())              # (B, 13)
        labels.append(batch["label"])
        ids += list(batch["video_id"])
    return ids, torch.cat(probs).numpy(), torch.cat(labels).numpy()
