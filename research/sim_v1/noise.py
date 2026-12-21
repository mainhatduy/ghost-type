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

    width: int = 1280
    height: int = 720
    fov_deg: float = 65
    mirror: bool = False
    skip_prob: float = 0.0

    def __post_init__(self):
        if (
            self.width <= 0
            or self.height <= 0
            or not 0 < self.fov_deg < 180
            or self.camera_distance <= 0
        ):
            raise ValueError("Invalid camera dimensions, distance or field of view")
        for p in (
            self.frame_dropout_prob,
            self.landmark_dropout_prob,
            self.handedness_flicker_prob,
            self.skip_prob,
        ):
            if not 0 <= p <= 1:
                raise ValueError("Probabilities must be in [0, 1]")

    @staticmethod
    def sample(rng: np.random.Generator) -> CameraNoiseConfig:
        """Sample realistic camera viewpoint and MediaPipe noise parameters."""
        return CameraNoiseConfig(
            skip_prob=float(rng.uniform(0, 0.005)),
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
    # Camera on the +y side facing the user, image y down, optical axis +z.
    ca, sa = np.cos(az), np.sin(az)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0, 0, 1]])
    return np.array([[-1, 0, 0], [0, np.sin(el), -np.cos(el)], [0, -np.cos(el), -np.sin(el)]]) @ rz


def project_points(world: np.ndarray, cfg: CameraNoiseConfig) -> np.ndarray:
    """Normalized image xy, relative z in image-width units, wrist origin."""
    pts = world @ _camera_rotation(cfg.elevation_deg, cfg.azimuth_deg).T
    depth = pts[..., 2] + cfg.camera_distance
    if np.any(depth <= 0):
        raise ValueError("Landmark behind camera")
    focal = 0.5 / np.tan(np.deg2rad(cfg.fov_deg) / 2)
    image = pts.copy()
    image[..., 0] = 0.5 + (-1 if cfg.mirror else 1) * focal * pts[..., 0] / depth
    image[..., 1] = 0.5 + focal * (cfg.width / cfg.height) * pts[..., 1] / depth
    wrist = depth[..., :1]
    image[..., 2] = focal * (depth - wrist) / wrist
    return image


def projected_occlusions(landmarks, image, cfg):
    """Small point proxies for overlap, not visibility of a full hand mesh."""
    depth = landmarks @ _camera_rotation(cfg.elevation_deg, cfg.azimuth_deg)[2]
    xy = image[..., :2] * [cfg.width, cfg.height]
    result = np.empty_like(depth, dtype=bool)
    for start in range(0, len(depth), 128):
        part = slice(start, start + 128)
        d = depth[part].reshape(-1, 42)
        points = xy[part].reshape(-1, 42, 2)
        dx = points[:, :, None, 0] - points[:, None, :, 0]
        dy = points[:, :, None, 1] - points[:, None, :, 1]
        behind = d[:, :, None] > d[:, None, :] + 0.01
        covered = dx**2 + dy**2 < (0.004 * cfg.width) ** 2
        result[part] = (behind & covered).any(-1).reshape(-1, 2, 21)
    return result


def observe(landmarks, hand_present, rng, cfg):
    pts = project_points(landmarks, cfg)
    present = hand_present.copy()
    n = len(pts)
    visible = ((pts[..., :2] >= 0) & (pts[..., :2] <= 1)).all(-1)
    hidden = projected_occlusions(landmarks, pts, cfg) | ~visible
    present &= visible.sum(-1) >= 10
    pts += rng.normal(size=pts.shape) * [cfg.sigma_xy, cfg.sigma_xy, cfg.sigma_z]
    pts[..., 0:2] = np.clip(pts[..., 0:2], 0, 1)
    pts[..., 2] -= pts[..., :1, 2].copy()
    swapped = rng.random(n) < cfg.handedness_flicker_prob
    pts[swapped] = pts[swapped][:, ::-1]
    present[swapped] = present[swapped][:, ::-1]
    captured = rng.random(n) >= cfg.skip_prob
    present &= captured[:, None] & (rng.random((n, 2)) >= cfg.frame_dropout_prob)
    occluded = rng.random((n, 2, 21)) < cfg.landmark_dropout_prob
    hidden[swapped] = hidden[swapped][:, ::-1]
    pts[occluded | hidden] = np.nan
    pts[~present] = 0
    return pts.astype(np.float32), present, captured, swapped


def apply_camera_and_noise(
    landmarks: np.ndarray,
    hand_present: np.ndarray,
    rng: np.random.Generator,
    config: CameraNoiseConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    return observe(landmarks, hand_present, rng, config or CameraNoiseConfig.sample(rng))[:2]
