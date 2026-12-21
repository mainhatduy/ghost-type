"""Episode generator and persona-disjoint .npz + JSON metadata exporter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from research.sim_v1.keyboard import VirtualKeyboard
from research.sim_v1.kinematics import simulate_trajectory
from research.sim_v1.noise import CameraNoiseConfig, apply_camera_and_noise
from research.sim_v1.persona import STYLE_BUCKETS, TypingPersona, plan_keystrokes, sample_persona

SAMPLE_CORPUS: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog.",
    "pack my box with five dozen liquor jugs!",
    "sphinx of black quartz, judge my vow.",
    "how vexingly quick daft zebras jump?",
    "bright vixens jump; dozy fowl quack.",
    "wait - did you see the red fox, or not?",
    "she said, 'type fast, stay accurate!'",
    "zero-shot hand tracking works at sixty fps.",
)


@dataclass(frozen=True)
class KeyEvent:
    """Exportable keystroke event record."""

    frame_press: int
    frame_release: int
    token: str
    finger_id: int
    rel_x: float
    rel_y: float


@dataclass(frozen=True)
class Episode:
    """Complete simulated typing episode with landmarks, presence, and metadata."""

    landmarks: np.ndarray  # float32 (T, 2, 21, 3)
    hand_present: np.ndarray  # bool (T, 2)
    key_events: list[KeyEvent]
    persona_id: str
    style_bucket: str
    active_fingers: list[bool]
    text: str
    fps: int
    split: str
    seed: int


def assign_persona_split(persona_id: str) -> str:
    """Deterministically map a persona_id to train, val, or test (70/15/15)."""
    digest = hashlib.sha256(persona_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def generate_episode(
    persona: TypingPersona,
    text: str,
    seed: int,
    split: str | None = None,
    add_noise: bool = True,
    noise_config: CameraNoiseConfig | None = None,
) -> Episode:
    """Generate a single deterministic 60 FPS typing episode."""
    rng = np.random.default_rng(seed)
    keyboard = VirtualKeyboard(transform=persona.keyboard_transform)
    planned = plan_keystrokes(persona, keyboard, text, rng=rng, fps=60)
    landmarks_world, hand_present, raw_events = simulate_trajectory(persona, planned, fps=60)

    if add_noise:
        landmarks_out, hand_present_out = apply_camera_and_noise(
            landmarks_world, hand_present, rng=rng, config=noise_config
        )
    else:
        landmarks_out = landmarks_world.astype(np.float32)
        hand_present_out = hand_present

    events = [
        KeyEvent(
            frame_press=ev.frame_press,
            frame_release=ev.frame_release,
            token=ev.token,
            finger_id=ev.finger_id,
            rel_x=float(ev.rel_x),
            rel_y=float(ev.rel_y),
        )
        for ev in raw_events
    ]

    resolved_split = split if split is not None else assign_persona_split(persona.persona_id)
    return Episode(
        landmarks=landmarks_out,
        hand_present=hand_present_out,
        key_events=events,
        persona_id=persona.persona_id,
        style_bucket=persona.style_bucket,
        active_fingers=list(persona.active_fingers),
        text=text,
        fps=60,
        split=resolved_split,
        seed=seed,
    )


def export_episode(episode: Episode, out_dir: Path, episode_name: str) -> tuple[Path, Path]:
    """Write episode arrays to .npz and metadata + key_events to .json."""
    split_dir = out_dir / episode.split
    split_dir.mkdir(parents=True, exist_ok=True)

    npz_path = split_dir / f"{episode_name}.npz"
    json_path = split_dir / f"{episode_name}.json"

    np.savez_compressed(
        npz_path,
        landmarks=episode.landmarks.astype(np.float32),
        hand_present=episode.hand_present.astype(bool),
    )

    meta = {
        "persona_id": episode.persona_id,
        "style_bucket": episode.style_bucket,
        "active_fingers": episode.active_fingers,
        "text": episode.text,
        "fps": episode.fps,
        "split": episode.split,
        "seed": episode.seed,
        "num_frames": int(episode.landmarks.shape[0]),
        "key_events": [asdict(ev) for ev in episode.key_events],
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, json_path


def generate_dataset(
    out_dir: str | Path,
    num_personas: int = 20,
    episodes_per_persona: int = 3,
    seed: int = 42,
    add_noise: bool = True,
) -> list[dict[str, object]]:
    """Generate a persona-disjoint dataset across train, val, and test splits."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Partition personas deterministically so every split is non-empty for >= 3 personas
    n_train = max(1, int(round(0.70 * num_personas)))
    n_val = max(1, int(round(0.15 * num_personas))) if num_personas >= 3 else 0
    if n_train + n_val >= num_personas and num_personas >= 3:
        n_train = max(1, num_personas - 2)
        n_val = 1

    corpus_safe = [s for s in SAMPLE_CORPUS if ";" not in s]
    manifest: list[dict[str, object]] = []

    for p_idx in range(num_personas):
        if p_idx < n_train:
            split = "train"
        elif p_idx < n_train + n_val:
            split = "val"
        else:
            split = "test"

        persona_id = f"persona_{p_idx:04d}"
        style = STYLE_BUCKETS[p_idx % len(STYLE_BUCKETS)]
        persona = sample_persona(persona_id=persona_id, rng=rng, style_bucket=style)

        for e_idx in range(episodes_per_persona):
            ep_seed = int(rng.integers(0, 2**31 - 1))
            text = corpus_safe[(p_idx * episodes_per_persona + e_idx) % len(corpus_safe)]
            ep = generate_episode(
                persona=persona,
                text=text,
                seed=ep_seed,
                split=split,
                add_noise=add_noise,
            )
            ep_name = f"{persona_id}_ep{e_idx:03d}"
            npz_p, json_p = export_episode(ep, out_path, ep_name)
            manifest.append(
                {
                    "episode_id": ep_name,
                    "persona_id": persona_id,
                    "style_bucket": persona.style_bucket,
                    "split": split,
                    "npz": str(npz_p.relative_to(out_path)),
                    "json": str(json_p.relative_to(out_path)),
                }
            )

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
