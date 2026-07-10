"""
utils.py — shared helpers for landmark extraction and normalization.

Why normalize?
MediaPipe gives 21 landmarks per hand, each with (x, y, z) in image-relative
coordinates. Raw coordinates change with hand position and distance from the
camera. We remove that variance so the classifier learns the *shape* of the
gesture, not where/how far the hand happens to be:

  1. Translate: subtract the wrist landmark (index 0) from every point,
     so the wrist becomes the origin (position-invariant).
  2. Scale: divide by the largest distance from the wrist to any other
     landmark, so hand size / distance from camera doesn't matter
     (scale-invariant).

Result: a 63-dimensional vector (21 landmarks x 3 coords) that represents
hand *shape* alone.
"""

import numpy as np

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3


def landmarks_to_vector(hand_landmarks) -> np.ndarray:
    """Convert a MediaPipe NormalizedLandmarkList into a normalized 63-d vector."""
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )

    wrist = coords[0].copy()
    coords -= wrist

    max_dist = np.linalg.norm(coords, axis=1).max()
    if max_dist > 1e-6:
        coords /= max_dist

    return coords.flatten()
