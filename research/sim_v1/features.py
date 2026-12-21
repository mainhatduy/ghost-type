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


def _safe_normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm < 1e-6:
        return fallback
    return v / norm


def extract_canonical_features(
    landmarks: np.ndarray,
    hand_present: np.ndarray | None = None,
    fps: float = 60.0,
) -> CanonicalFeatures:
    """Convert raw (T, 2, 21, 3) landmarks into canonical hand-plane pos/vel/acc.

    Handles missing hands (hand_present == False) and individual NaN/Inf landmark
    dropouts without ever producing NaN or Inf outputs.
    """
    pts_in = np.asarray(landmarks, dtype=np.float64)
    if pts_in.ndim != 4 or pts_in.shape[1:] != (2, 21, 3):
        raise ValueError(f"Expected landmarks shape (T, 2, 21, 3), got {pts_in.shape}")

    t_len = pts_in.shape[0]
    present = (
        np.ones((t_len, 2), dtype=bool)
        if hand_present is None
        else np.asarray(hand_present, dtype=bool)
    )
    if present.shape != (t_len, 2):
        raise ValueError(f"Expected hand_present shape ({t_len}, 2), got {present.shape}")

    pos = np.zeros((t_len, 2, 21, 3), dtype=np.float64)
    default_ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    default_ey = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    default_ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for t in range(t_len):
        for h in range(2):
            if not present[t, h]:
                continue
            hand_pts = pts_in[t, h]
            wrist = hand_pts[WRIST]
            if not np.all(np.isfinite(wrist)):
                continue

            # Translate relative to wrist; zero out any dropped individual joints
            centered = hand_pts - wrist[None, :]
            bad_joints = ~np.all(np.isfinite(centered), axis=-1)
            if np.any(bad_joints):
                centered[bad_joints] = 0.0

            mid_mcp = centered[MIDDLE_MCP]
            idx_mcp = centered[INDEX_MCP]
            pnk_mcp = centered[PINKY_MCP]

            scale = float(np.linalg.norm(mid_mcp))
            if scale < 1e-5:
                scale = float(np.linalg.norm(idx_mcp - pnk_mcp))
            if scale < 1e-5:
                continue

            e_y = _safe_normalize(mid_mcp, default_ey)
            across = idx_mcp - pnk_mcp
            if float(np.linalg.norm(across)) < 1e-5:
                across = default_ex
            e_z = _safe_normalize(np.cross(across, e_y), default_ez)
            e_x = _safe_normalize(np.cross(e_y, e_z), default_ex)

            basis = np.column_stack((e_x, e_y, e_z))
            pos[t, h] = (centered / scale) @ basis

    dt = 1.0 / max(float(fps), 1.0)
    if t_len >= 2:
        vel = np.gradient(pos, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)
    else:
        vel = np.zeros_like(pos)
        acc = np.zeros_like(pos)

    if hand_present is not None:
        vel[~present] = 0.0
        acc[~present] = 0.0

    pos = np.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    vel = np.nan_to_num(vel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    acc = np.nan_to_num(acc, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    stacked = np.concatenate([pos, vel, acc], axis=-1).astype(np.float32)

    return CanonicalFeatures(pos=pos, vel=vel, acc=acc, stacked=stacked)
