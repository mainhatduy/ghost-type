"""Canonical hand-plane feature extraction with velocity & acceleration derivatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.sim_v1.hand_model import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST


@dataclass(frozen=True)
class CanonicalFeatures:
    """Scale-normalized hand-plane coordinates and temporal derivatives."""

    pos: np.ndarray  # (T, 2, 21, 3) float32
    vel: np.ndarray  # (T, 2, 21, 3) float32
    acc: np.ndarray  # (T, 2, 21, 3) float32
    stacked: np.ndarray  # (T, 2, 21, 9) float32


class FeatureStream:
    """Anchor at the first usable pose. A missing joint breaks its derivative history."""

    def __init__(self):
        self.basis = None
        self.prev = np.zeros((2, 21, 3))
        self.vel = np.zeros_like(self.prev)
        self.valid = np.zeros((2, 21), bool)
        self.moving = self.valid.copy()
        self.time = None

    def step(self, points, present, timestamp):
        pts = np.asarray(points, dtype=np.float64)
        valid = np.asarray(present)[:, None] & np.isfinite(pts).all(-1)
        if self.time is not None and timestamp <= self.time:
            raise ValueError("Expected increasing timestamps")
        if self.basis is None:
            for h in (0, 1):
                if not valid[h, [WRIST, INDEX_MCP, PINKY_MCP, MIDDLE_MCP]].all():
                    continue
                x = (pts[h, INDEX_MCP] - pts[h, PINKY_MCP]) * (1 if h == 0 else -1)
                y = pts[h, MIDDLE_MCP] - pts[h, WRIST]
                z = np.cross(x, y)
                scale = np.linalg.norm(x)
                if scale < 1e-7 or np.linalg.norm(z) < 1e-9:
                    continue
                x /= scale
                z /= np.linalg.norm(z)
                self.basis = np.column_stack((x, np.cross(z, x), z)) / scale
                self.origin = pts[h, WRIST].copy()
                break
        pos = np.zeros_like(self.prev)
        if self.basis is not None:
            pos[valid] = (pts[valid] - self.origin) @ self.basis
        else:
            valid[:] = False
        dt = timestamp - self.time if self.time is not None else 1
        moving = valid & self.valid
        vel = np.where(moving[..., None], (pos - self.prev) / dt, 0)
        acc = np.where((moving & self.moving)[..., None], (vel - self.vel) / dt, 0)
        self.prev, self.vel, self.valid, self.moving, self.time = pos, vel, valid, moving, timestamp
        return np.concatenate((pos, vel, acc), axis=-1).astype(np.float32)


def extract_canonical_features(
    landmarks: np.ndarray,
    hand_present: np.ndarray | None = None,
    fps: float = 60.0,
    timestamps: np.ndarray | None = None,
) -> CanonicalFeatures:
    """Run the same prefix-only transform used in streaming inference."""
    n = len(landmarks)
    present = np.ones((n, 2), bool) if hand_present is None else np.asarray(hand_present, bool)
    if landmarks.shape != (n, 2, 21, 3) or present.shape != (n, 2) or fps <= 0:
        raise ValueError("Invalid landmark, mask shape or fps")
    times = np.arange(n) / fps if timestamps is None else np.asarray(timestamps)
    if times.shape != (n,) or not np.isfinite(times).all():
        raise ValueError("Invalid timestamps")
    stream = FeatureStream()
    stacked = np.empty((n, 2, 21, 9), dtype=np.float32)
    for i in range(n):
        stacked[i] = stream.step(landmarks[i], present[i], times[i])
    return CanonicalFeatures(stacked[..., :3], stacked[..., 3:6], stacked[..., 6:], stacked)
