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

    # Estimate one shared episode-level canonical typing-plane frame from valid poses
    midpoints: list[np.ndarray] = []
    lr_axes: list[np.ndarray] = []
    fwd_axes: list[np.ndarray] = []
    palm_widths: list[float] = []
    single_wrists: list[np.ndarray] = []

    for t in range(t_len):
        w_l_ok = bool(present[t, 0] and np.all(np.isfinite(pts_in[t, 0, WRIST])))
        w_r_ok = bool(present[t, 1] and np.all(np.isfinite(pts_in[t, 1, WRIST])))
        if w_l_ok and w_r_ok:
            w_l = pts_in[t, 0, WRIST]
            w_r = pts_in[t, 1, WRIST]
            midpoints.append(0.5 * (w_l + w_r))
            diff = w_r - w_l
            if float(np.linalg.norm(diff)) > 1e-5:
                lr_axes.append(diff)
        elif w_l_ok:
            single_wrists.append(pts_in[t, 0, WRIST])
        elif w_r_ok:
            single_wrists.append(pts_in[t, 1, WRIST])

        for h in range(2):
            if not present[t, h]:
                continue
            w = pts_in[t, h, WRIST]
            m = pts_in[t, h, MIDDLE_MCP]
            idx_m = pts_in[t, h, INDEX_MCP]
            pnk_m = pts_in[t, h, PINKY_MCP]
            if np.all(np.isfinite(w)) and np.all(np.isfinite(m)):
                fwd = m - w
                if float(np.linalg.norm(fwd)) > 1e-5:
                    fwd_axes.append(fwd)
            if np.all(np.isfinite(idx_m)) and np.all(np.isfinite(pnk_m)):
                pw = float(np.linalg.norm(idx_m - pnk_m))
                if np.isfinite(pw) and pw > 1e-5:
                    palm_widths.append(pw)

    # Use rotation-equivariant mean for 3D vectors (origin, e_x, e_y) and median for scalar scale
    if midpoints:
        origin = np.mean(np.stack(midpoints, axis=0), axis=0)
    elif single_wrists:
        origin = np.mean(np.stack(single_wrists, axis=0), axis=0)
    else:
        origin = np.zeros(3, dtype=np.float64)

    scale = float(np.median(palm_widths)) if palm_widths else 1.0
    if not np.isfinite(scale) or scale < 1e-5:
        scale = 1.0

    if lr_axes:
        e_x = _safe_normalize(np.mean(np.stack(lr_axes, axis=0), axis=0), default_ex)
    else:
        e_x = default_ex

    if fwd_axes:
        fwd_avg = np.mean(np.stack(fwd_axes, axis=0), axis=0)
        fwd_orth = fwd_avg - float(np.dot(fwd_avg, e_x)) * e_x
        e_y = _safe_normalize(fwd_orth, default_ey)
    else:
        e_y = _safe_normalize(default_ey - float(np.dot(default_ey, e_x)) * e_x, default_ey)

    e_z = _safe_normalize(np.cross(e_x, e_y), default_ez)
    # Re-orthogonalize e_y in case of near-collinear fallback
    e_y = _safe_normalize(np.cross(e_z, e_x), default_ey)
    basis = np.column_stack((e_x, e_y, e_z))

    for t in range(t_len):
        for h in range(2):
            if not present[t, h]:
                continue
            hand_pts = pts_in[t, h]
            bad_joints = ~np.all(np.isfinite(hand_pts), axis=-1)
            safe_pts = hand_pts.copy()
            if np.any(bad_joints):
                safe_pts[bad_joints] = origin
            transformed = ((safe_pts - origin[None, :]) / scale) @ basis
            if np.any(bad_joints):
                transformed[bad_joints] = 0.0
            pos[t, h] = transformed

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
