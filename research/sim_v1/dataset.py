"""Episode generator and persona-disjoint .npz + JSON metadata exporter."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from research.sim_v1.hand_model import BONE_EDGES, FINGERTIP_INDICES
from research.sim_v1.keyboard import (
    KeyboardTransform,
    VirtualKeyboard,
    apply_backspaces,
    char_to_token,
)
from research.sim_v1.kinematics import simulate_trajectory
from research.sim_v1.noise import CameraNoiseConfig, observe, project_points
from research.sim_v1.persona import TypingPersona, plan_keystrokes

SAMPLE_CORPUS: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog.",
    "pack my box with five dozen liquor jugs!",
    "sphinx of black quartz, judge my vow.",
    "how vexingly quick daft zebras jump?",
    "bright vixens jump, dozy fowl quack.",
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
    event_id: int
    frame_peak: int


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
    world_xyz_m: np.ndarray
    frame_captured: np.ndarray
    swapped: np.ndarray
    recipe: dict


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
    *,
    motion: str | None = None,
    blend: float = 0.0,
    shift: float = 0.0,
    edits: dict[int, dict[str, int]] | None = None,
) -> Episode:
    """Build a replayable episode. Seeds for the camera and motor plan are independent."""
    if not persona.wpm > 0 or not 0 <= persona.typo_prob <= 1:
        raise ValueError("Invalid typing speed or typo probability")
    if split is not None and split not in (("research",) if motion else ("train", "val", "test")):
        raise ValueError("Invalid split")
    camera_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
    camera = noise_config or CameraNoiseConfig.sample(np.random.default_rng(camera_seed))
    keyboard = VirtualKeyboard(persona.keyboard_transform)
    planned = plan_keystrokes(
        persona, keyboard, text, rng=np.random.default_rng(seed), edits=None if motion else edits
    )
    if motion:
        from research.typing_motion.synthesis import generate

        world, events, source = generate(motion, planned, persona, seed, blend, shift, edits)
        present = np.ones((len(world), 2), bool)
        split = "research"
    else:
        world, present, raw = simulate_trajectory(persona, planned, blend=blend, shift=shift)
        world = world.astype(np.float32)
        events = [
            KeyEvent(**asdict(ev), event_id=i, frame_peak=round((k.t_press + k.t_release) * 30))
            for i, (ev, k) in enumerate(zip(raw, planned, strict=True))
        ]
    if add_noise:
        landmarks, present, captured, swapped = observe(
            world, present, np.random.default_rng(noise_seed), camera
        )
    else:
        landmarks = world.copy()
        captured, swapped = np.ones(len(world), bool), np.zeros(len(world), bool)
    split = split or assign_persona_split(persona.persona_id)
    recipe = dict(
        core_version=2,
        persona=asdict(persona),
        text=text,
        seed=seed,
        split=split,
        camera=asdict(camera),
        add_noise=add_noise,
        blend=blend,
        shift=shift,
        edits={str(i): edit for i, edit in (edits or {}).items()},
    )
    if motion:
        recipe.update(motion=motion, reference=source)
    return Episode(
        landmarks,
        present,
        events,
        persona.persona_id,
        persona.style_bucket,
        list(persona.active_fingers),
        apply_backspaces([e.token for e in events]),
        60,
        split,
        seed,
        world,
        captured,
        swapped,
        recipe,
    )


def replay(recipe: dict) -> Episode:
    if recipe["core_version"] != 2:
        raise ValueError("Unsupported core version")
    data = dict(recipe["persona"])
    data["keyboard_transform"] = KeyboardTransform(**data["keyboard_transform"])
    data["active_fingers"] = tuple(data["active_fingers"])
    return generate_episode(
        TypingPersona(**data),
        recipe["text"],
        recipe["seed"],
        recipe["split"],
        recipe["add_noise"],
        CameraNoiseConfig(**recipe["camera"]),
        motion=recipe.get("motion"),
        blend=recipe["blend"],
        shift=recipe["shift"],
        edits={int(i): entry for i, entry in recipe["edits"].items()},
    )


def atomic_write(path: Path, write):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            write(tmp)
            tmp.flush()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def write_json(path: Path, data):
    atomic_write(path, lambda f: f.write(json.dumps(data, indent=2, allow_nan=False).encode()))


def export_episode(episode: Episode, out_dir: Path, episode_name: str) -> tuple[Path, Path]:
    if Path(episode_name).name != episode_name or not episode_name:
        raise ValueError("Expected a simple episode name")
    if episode.recipe.get("motion") and episode.split != "research":
        raise ValueError("Motion reference exports must stay in the research split")
    root = Path(out_dir) / episode.split
    npz = root / (episode_name + ".npz")
    meta_path = root / (episode_name + ".json")
    n = len(episode.landmarks)
    atomic_write(
        npz,
        lambda f: np.savez_compressed(
            f,
            **(
                {"credit": episode.recipe["reference"]["credit"]}
                if episode.recipe.get("motion")
                else {}
            ),
            landmarks=episode.landmarks,
            hand_present=episode.hand_present,
            world_xyz_m=episode.world_xyz_m,
            ideal_xy=project_points(
                episode.world_xyz_m, CameraNoiseConfig(**episode.recipe["camera"])
            )[..., :2].astype(np.float32),
            frame_captured=episode.frame_captured,
            swapped=episode.swapped,
            timestamps=np.arange(n, dtype=float) / episode.fps,
        ),
    )
    meta = {
        k: getattr(episode, k)
        for k in (
            "persona_id",
            "style_bucket",
            "active_fingers",
            "text",
            "fps",
            "split",
            "seed",
            "recipe",
        )
    }
    meta.update(
        schema=2,
        num_frames=n,
        coordinates="image_xy_wrist_z" if episode.recipe["add_noise"] else "world_m",
        hands=["left", "right"],
        edges=BONE_EDGES,
        tips=FINGERTIP_INDICES,
        target=apply_backspaces([char_to_token(ch) for ch in episode.recipe["text"]]),
        key_events=[asdict(ev) for ev in episode.key_events],
        sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),
    )
    write_json(meta_path, meta)
    return npz, meta_path


def read_episode(path: Path):
    meta = json.loads(path.read_text())
    if meta.get("schema") != 2:
        raise ValueError("Legacy episode with ambiguous coordinates. Regenerate with Core v2.")
    npz = path.with_suffix(".npz")
    if hashlib.sha256(npz.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Incomplete or mismatched episode")
    with np.load(npz, allow_pickle=False) as f:
        arrays = dict(f)
    return meta, arrays


def generate_dataset(
    out_dir: str | Path,
    num_personas: int = 20,
    episodes_per_persona: int = 3,
    seed: int = 42,
    add_noise: bool = True,
    *,
    workers: int = 1,
):
    from research.sim_v1.batch import build

    return build(Path(out_dir), num_personas, episodes_per_persona, seed, add_noise, workers)
