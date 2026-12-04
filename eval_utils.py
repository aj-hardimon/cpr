"""Metrics for Part 2 (optical flow) and Part 3 (pose), plus the pose-result reader.
numpy + OpenCV only: no torch, no GPU. NEW FILE. Used by eval_flow.py, eval_pose.py and extract_cache.py."""
import cv2
import numpy as np


# ------------------------------------------------------------------ Part 2: optical flow
def clip_flow(flow, limit=20.0):
    """The reference flow saturates at +-20 px, so clip our flow the same way before comparing."""
    return np.clip(flow, -limit, limit)


def endpoint_error(flow, ref):
    """EPE per pixel. flow, ref: (H, W, 2) in pixels. Returns (H, W)."""
    return np.sqrt(((flow - ref) ** 2).sum(axis=-1))


def warp_back(next_frame, flow):
    """Sample frame k+1 at (x + u, y + v). If the flow is right, the result looks like frame k.
    Returns (warped frame, valid mask). valid = False where the sample point lies outside the image."""
    H, W = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_x, map_y = gx + flow[..., 0], gy + flow[..., 1]
    warped = cv2.remap(next_frame, map_x.astype(np.float32), map_y.astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = (map_x >= 0) & (map_x <= W - 1) & (map_y >= 0) & (map_y <= H - 1)
    return warped, valid


def photometric_error(frame_k, frame_k1, flow):
    """Mean absolute pixel difference between frame k and frame k+1 warped back by `flow` (valid pixels only).
    It needs no reference flow, so it can judge our flow AND the reference flow."""
    warped, valid = warp_back(frame_k1, flow)
    diff = np.abs(warped.astype(np.float32) - frame_k.astype(np.float32)).mean(axis=-1)
    return float(diff[valid].mean())


def flow_pair_metrics(flow, ref, frame_k, frame_k1, outlier_px=3.0):
    """All Part 2 numbers for one frame pair (flow, ref: (H, W, 2) pixels; frames: uint8 (H, W, 3))."""
    flow = clip_flow(flow)
    epe = endpoint_error(flow, ref)
    return {"epe": float(epe.mean()),
            "outlier_pct": float(100.0 * (epe > outlier_px).mean()),
            "photo_ours": photometric_error(frame_k, frame_k1, flow),
            "photo_ref": photometric_error(frame_k, frame_k1, ref)}


# ------------------------------------------------------------------ Part 3: pose
def pose_from_result(r):
    """One Ultralytics result -> (17, 3) float32 = x/W, y/H, confidence of the MOST CONFIDENT person.
    Zeros if no person was found. (Multiply x, y by the frame width, height to get pixels.)"""
    out = np.zeros((17, 3), np.float32)
    if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
        return out
    i = int(r.boxes.conf.argmax())
    H, W = r.orig_shape
    xy = r.keypoints.xy[i].cpu().numpy()
    cf = r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None else np.ones(17)
    out[:, 0], out[:, 1], out[:, 2] = xy[:, 0] / W, xy[:, 1] / H, cf
    return out


def pose_errors(pred_xy, ref_xy, ref_conf, min_conf=0.3, pck_frac=0.05, norm=540.0):
    """Compare predicted and reference COCO keypoints. Both in the SAME pixel frame (960 x 540).
    pred_xy, ref_xy: (N, 17, 2).  ref_conf: (N, 17). Only keypoints the reference trusts (conf > min_conf) count.
    "Close" = within pck_frac * norm pixels (default 5% of the frame height = 27 px).
    Returns the mean error in px, PCK (share of close keypoints) and the mean error of each of the 17 keypoints."""
    dist = np.linalg.norm(pred_xy - ref_xy, axis=-1)                    # (N, 17) pixels
    ok = ref_conf > min_conf
    per_kp = [float(dist[:, k][ok[:, k]].mean()) if ok[:, k].any() else float("nan") for k in range(17)]
    return {"mean_err_px": float(dist[ok].mean()), "pck": float((dist[ok] < pck_frac * norm).mean()),
            "per_keypoint_px": per_kp, "n_compared": int(ok.sum())}
