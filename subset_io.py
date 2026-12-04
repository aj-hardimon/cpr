"""Readers for the 100-video report subset (Parts 2 and 3). NEW FILE. YOU MUST FILL IN THE BODIES.

Why empty: the format of flow_pose_subset/ is described in flow_pose_subset/README.md on the SCC. I have not seen
that file, so I do not guess it. Open it, then implement the four functions below. Keep the return types exactly
as written: eval_flow.py and eval_pose.py rely on them.
"""
import os
import sys

sys.path.append("/projectnb/cs541/materials/cpr_challenge/starter")
from cpr_data import subset_dir          # noqa: E402   returns the folder of the 100-video subset

SUBSET = subset_dir()                    # on the SCC: read in place, nothing is copied


def list_videos():
    """Return the list of the 100 video names (str) in the subset."""
    raise NotImplementedError("read flow_pose_subset/README.md, then list the videos of " + SUBSET)


def load_frames(video):
    """Return the frames of one video as a uint8 RGB array (N, 540, 960, 3)."""
    raise NotImplementedError


def load_ref_flow(video):
    """Return the reference flow as float32 (N-1, 540, 960, 2), in pixels.  Pair k is frame k -> frame k+1.
    Channel 0 = dx (right), channel 1 = dy (down)."""
    raise NotImplementedError


def load_ref_keypoints(video):
    """Return the reference keypoints as float32 (N, 17, 3) = x, y, confidence, in the 960 x 540 frame.
    The README says: use the first 17 points of the reference and divide its x, y by 4."""
    raise NotImplementedError
