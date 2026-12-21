"""Webcam MediaPipe projection, anisotropic depth jitter, dropouts, and flicker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraNoiseConfig:
    """Parameters for 60 FPS front-angled/elevated webcam MediaPipe noise."""

    elevation_deg: float = 42.0
    azimuth_deg: float = 0.0
    camera_distance: float = 0.55
    sigma_xy: float = 0.0018
    sigma_z: float = 0.0055
    frame_dropout_prob: float = 0.005
    landmark_dropout_prob: float = 0.004
    handedness_flicker_prob: float = 0.002

    @staticmethod
    def sample(rng: np.random.Generator) -> CameraNoiseConfig:
        """Sample realistic camera viewpoint and MediaPipe noise parameters."""
        return CameraNoiseConfig(
            elevation_deg=float(rng.uniform(30.0, 58.0)),
            azimuth_deg=float(rng.uniform(-14.0, 14.0)),
            camera_distance=float(rng.uniform(0.45, 0.70)),
            sigma_xy=float(rng.uniform(0.0012, 0.0030)),
            sigma_z=float(rng.uniform(0.0040, 0.0095)),
            frame_dropout_prob=float(rng.uniform(0.0, 0.01)),
            landmark_dropout_prob=float(rng.uniform(0.0, 0.008)),
            handedness_flicker_prob=float(rng.uniform(0.0, 0.004)),
        )


def _camera_rotation(elevation_deg: float, azimuth_deg: float) -> np.ndarray:
    """World-to-camera 3x3 rotation matrix for an elevated front-angled webcam."""
    el = np.deg2rad(elevation_deg)
    az = np.deg2rad(azimuth_deg)
    # Camera sits in +y (front of keyboard), +z (elevated), looking toward origin
    # First rotate around world z by azimuth, then pitch down by (90 - elevation) around x
    ca, sa = np.cos(az), np.sin(az)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    tilt = np.pi / 2.0 - el
    ct, st = np.cos(tilt), np.sin(tilt)
    # Flip y/z so camera +z points away from camera (depth), +x right, +y down
    rx = np.array([[1.0, 0.0, 0.0], [0.0, -ct, -st], [0.0, st, -ct]], dtype=np.float64)
    return rx @ rz


def apply_camera_and_noise(
    landmarks: np.ndarray,
    hand_present: np.ndarray,
    rng: np.random.Generator,
    config: CameraNoiseConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world landmarks to camera coordinates and apply MediaPipe-like noise.

    Args:
        landmarks: (T, 2, 21, 3) world-space coordinates in meters.
        hand_present: (T, 2) boolean presence mask.
        rng: numpy Generator for deterministic noise.
        config: optional CameraNoiseConfig (sampled if None).

    Returns:
        (noisy_landmarks float32 (T, 2, 21, 3), noisy_hand_present bool (T, 2))
    """
    cfg = config or CameraNoiseConfig.sample(rng)
    pts = np.asarray(landmarks, dtype=np.float64).copy()
    present = np.asarray(hand_present, dtype=bool).copy()
    t_len = pts.shape[0]

    # 1. Camera projection (world -> camera frame)
    rot_cam = _camera_rotation(cfg.elevation_deg, cfg.azimuth_deg)
    cam_offset = np.array([0.0, 0.0, cfg.camera_distance], dtype=np.float64)
    pts = (pts @ rot_cam.T) + cam_offset

    # 2. Anisotropic Gaussian jitter (larger depth noise on z than x, y)
    noise = np.empty_like(pts)
    noise[..., 0] = rng.normal(0.0, cfg.sigma_xy, size=pts.shape[:-1])
    noise[..., 1] = rng.normal(0.0, cfg.sigma_xy, size=pts.shape[:-1])
    noise[..., 2] = rng.normal(0.0, cfg.sigma_z, size=pts.shape[:-1])
    pts = pts + noise

    # 3. Optional handedness flicker (rare 1-frame left/right swap)
    if cfg.handedness_flicker_prob > 0.0:
        flicker = rng.random(t_len) < cfg.handedness_flicker_prob
        if np.any(flicker):
            pts[flicker] = pts[flicker][:, [1, 0], :, :]
            present[flicker] = present[flicker][:, [1, 0]]

    # 4. Rare per-hand frame dropouts
    if cfg.frame_dropout_prob > 0.0:
        drop_hand = rng.random((t_len, 2)) < cfg.frame_dropout_prob
        present = present & (~drop_hand)
    pts[~present] = 0.0

    # 5. Rare individual landmark dropouts (set to NaN, handled by feature extractor)
    if cfg.landmark_dropout_prob > 0.0:
        drop_lm = (rng.random((t_len, 2, 21)) < cfg.landmark_dropout_prob) & present[..., None]
        pts[drop_lm] = np.nan

    return pts.astype(np.float32), present
