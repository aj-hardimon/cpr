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


# ------------------------------------------------------------------------------------------
# Freezing
# ------------------------------------------------------------------------------------------
def set_trainable(model, unfreeze_blocks):
    """Freeze everything, then unfreeze from the output side.
    0 = only the new `proj` layer.   1 = the whole head (blocks[5]).   2 = head + blocks[4].   ... """
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_blocks <= 0:
        trainable = [model.blocks[-1].proj]
    else:
        trainable = list(model.blocks[-unfreeze_blocks:])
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
    """x: float (B, K, 3, T, H, W). All B*K clips run as one batch. Returns logits (B, K, num_classes)."""
    B, K = x.shape[:2]
    return model(x.flatten(0, 1)).view(B, K, -1)


@torch.no_grad()
def predict_probs(model, loader, device, use_amp):
    """Run a loader through the model. Returns (video_ids, probs[N, 13], labels[N, 13]).
    probs = sigmoid(logits), averaged over the K clips of each video."""
    model.eval()
    ids, probs, labels = [], [], []
    for batch in loader:
        x = to_model_input(batch["rgb"].to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = forward_clips(model, x)                                   # (B, K, 13)
        probs.append(torch.sigmoid(logits.float()).mean(1).cpu())              # (B, 13)
        labels.append(batch["label"])
        ids += list(batch["video_id"])
    return ids, torch.cat(probs).numpy(), torch.cat(labels).numpy()
