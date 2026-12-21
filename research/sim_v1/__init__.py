"""Phase 1: GhostType 60 FPS kinematic hand-landmark simulator."""

from research.sim_v1.dataset import Episode, KeyEvent, generate_dataset, generate_episode
from research.sim_v1.features import CanonicalFeatures, extract_canonical_features
from research.sim_v1.hand_model import BONE_EDGES, FINGERTIP_INDICES, HandSkeleton
from research.sim_v1.keyboard import KEY_PITCH, KeyboardTransform, VirtualKeyboard
from research.sim_v1.kinematics import simulate_trajectory
from research.sim_v1.noise import CameraNoiseConfig, apply_camera_and_noise
from research.sim_v1.persona import FINGER_NAMES, STYLE_BUCKETS, TypingPersona, sample_persona

__all__ = [
    "BONE_EDGES",
    "CameraNoiseConfig",
    "CanonicalFeatures",
    "Episode",
    "FINGERTIP_INDICES",
    "FINGER_NAMES",
    "HandSkeleton",
    "KEY_PITCH",
    "KeyEvent",
    "KeyboardTransform",
    "STYLE_BUCKETS",
    "TypingPersona",
    "VirtualKeyboard",
    "apply_camera_and_noise",
    "extract_canonical_features",
    "generate_dataset",
    "generate_episode",
    "sample_persona",
    "simulate_trajectory",
]
