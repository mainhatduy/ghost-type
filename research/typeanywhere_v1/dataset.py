"""Motion-Matching dataset builder and on-the-fly 3D-to-2.5D PyTorch Dataset."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from research.sim_v1.dataset import generate_episode
from research.sim_v1.keyboard import VOCAB_TOKENS
from research.sim_v1.noise import CameraNoiseConfig, observe
from research.sim_v1.persona import STYLE_BUCKETS, sample_persona
from research.typeanywhere_v1.corpus import (
    TEST_DONORS,
    TEST_PHRASES,
    TRAIN_DONORS,
    TRAIN_PHRASES,
    VAL_DONORS,
    VAL_PHRASES,
    validate_no_leakage,
)
from research.typeanywhere_v1.features import extract_motion_features
from research.typing_motion.import_hwt import CREDIT

TOKEN_TO_KEY_IDX: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB_TOKENS)}
KEY_IDX_TO_TOKEN: tuple[str, ...] = VOCAB_TOKENS
CTC_BLANK_IDX: int = 0
NUM_CTC_CLASSES: int = len(VOCAB_TOKENS) + 1  # 35 (0=blank, 1..34=VOCAB_TOKENS)
NUM_KEY_CLASSES: int = len(VOCAB_TOKENS)  # 34
NUM_FINGERS: int = 10

# 33 non-backspace printable tokens for MotionBertForTyping
PRINTABLE_TOKENS: tuple[str, ...] = tuple(tok for tok in VOCAB_TOKENS if tok != "backspace")
TOKEN_TO_PRINTABLE_IDX: dict[str, int] = {tok: i for i, tok in enumerate(PRINTABLE_TOKENS)}
NUM_PRINTABLE_CLASSES: int = len(PRINTABLE_TOKENS)  # 33


@dataclass(frozen=True)
class EpisodeSpec:
    """Declarative specification for generating one episode."""

    episode_id: str
    split: str
    kind: str  # "motion", "sim", or "idle"
    donor: str | None
    style_bucket: str
    text: str
    seed: int
    wpm: float
    blend: float
    shift: float
    elevation_bucket: str  # "front", "desk_view", or "random"
    elevation_deg: float
    azimuth_deg: float
    camera_distance: float


def _build_episode_specs(
    *,
    smoke: bool = False,
    seed: int = 20261221,
) -> dict[str, list[EpisodeSpec]]:
    """Build donor-disjoint and phrase-disjoint train/val/test episode specs."""
    validate_no_leakage()
    rng = np.random.default_rng(seed)

    train_specs: list[EpisodeSpec] = []
    if smoke:
        # Compact smoke set covering all splits, styles, and kinds.
        for di, donor in enumerate(TRAIN_DONORS[:1]):
            for si, style in enumerate(STYLE_BUCKETS[:2]):
                for pi in range(6):
                    text = TRAIN_PHRASES[(di * 30 + si * 6 + pi) % len(TRAIN_PHRASES)]
                    train_specs.append(
                        EpisodeSpec(
                            episode_id=f"train_m_{donor}_{si}_{pi:03d}",
                            split="train",
                            kind="motion",
                            donor=donor,
                            style_bucket=style,
                            text=text,
                            seed=seed + len(train_specs),
                            wpm=float(rng.uniform(38.0, 98.0)),
                            blend=float(rng.uniform(0.0, 1.0)),
                            shift=float(rng.uniform(-0.06, 0.06)),
                            elevation_bucket="random",
                            elevation_deg=float(rng.uniform(30.0, 84.0)),
                            azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                            camera_distance=float(rng.uniform(0.35, 0.75)),
                        )
                    )
        for i in range(2):
            train_specs.append(
                EpisodeSpec(
                    episode_id=f"train_idle_{i:03d}",
                    split="train",
                    kind="idle",
                    donor=TRAIN_DONORS[0],
                    style_bucket="10-finger",
                    text="",
                    seed=seed + 10000 + i,
                    wpm=60.0,
                    blend=float(rng.uniform(0.0, 0.5)),
                    shift=0.0,
                    elevation_bucket="random",
                    elevation_deg=float(rng.uniform(30.0, 84.0)),
                    azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                    camera_distance=float(rng.uniform(0.35, 0.75)),
                )
            )
        for i in range(4):
            train_specs.append(
                EpisodeSpec(
                    episode_id=f"train_sim_{i:03d}",
                    split="train",
                    kind="sim",
                    donor=None,
                    style_bucket=STYLE_BUCKETS[i % len(STYLE_BUCKETS)],
                    text=TRAIN_PHRASES[i % len(TRAIN_PHRASES)],
                    seed=seed + 20000 + i,
                    wpm=float(rng.uniform(38.0, 98.0)),
                    blend=0.0,
                    shift=0.0,
                    elevation_bucket="random",
                    elevation_deg=float(rng.uniform(30.0, 84.0)),
                    azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                    camera_distance=float(rng.uniform(0.35, 0.75)),
                )
            )
    else:
        # 2,250 Motion-Matching (3 donors x 5 styles x 150) + 150 idle + 600 sim = 3,000
        for di, donor in enumerate(TRAIN_DONORS):
            for si, style in enumerate(STYLE_BUCKETS):
                for pi in range(150):
                    phrase_idx = (di * 750 + si * 150 + pi) % len(TRAIN_PHRASES)
                    train_specs.append(
                        EpisodeSpec(
                            episode_id=f"train_m_{donor}_{si}_{pi:03d}",
                            split="train",
                            kind="motion",
                            donor=donor,
                            style_bucket=style,
                            text=TRAIN_PHRASES[phrase_idx],
                            seed=seed + len(train_specs),
                            wpm=float(rng.uniform(38.0, 98.0)),
                            blend=float(rng.uniform(0.0, 1.0)),
                            shift=float(rng.uniform(-0.06, 0.06)),
                            elevation_bucket="random",
                            elevation_deg=float(rng.uniform(30.0, 84.0)),
                            azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                            camera_distance=float(rng.uniform(0.35, 0.75)),
                        )
                    )
        for i in range(150):
            donor = TRAIN_DONORS[i % len(TRAIN_DONORS)]
            train_specs.append(
                EpisodeSpec(
                    episode_id=f"train_idle_{i:03d}",
                    split="train",
                    kind="idle",
                    donor=donor,
                    style_bucket=STYLE_BUCKETS[i % len(STYLE_BUCKETS)],
                    text="",
                    seed=seed + 10000 + i,
                    wpm=60.0,
                    blend=float(rng.uniform(0.0, 1.0)),
                    shift=float(rng.uniform(-0.06, 0.06)),
                    elevation_bucket="random",
                    elevation_deg=float(rng.uniform(30.0, 84.0)),
                    azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                    camera_distance=float(rng.uniform(0.35, 0.75)),
                )
            )
        for i in range(600):
            train_specs.append(
                EpisodeSpec(
                    episode_id=f"train_sim_{i:03d}",
                    split="train",
                    kind="sim",
                    donor=None,
                    style_bucket=STYLE_BUCKETS[i % len(STYLE_BUCKETS)],
                    text=TRAIN_PHRASES[i % len(TRAIN_PHRASES)],
                    seed=seed + 20000 + i,
                    wpm=float(rng.uniform(38.0, 98.0)),
                    blend=0.0,
                    shift=0.0,
                    elevation_bucket="random",
                    elevation_deg=float(rng.uniform(30.0, 84.0)),
                    azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                    camera_distance=float(rng.uniform(0.35, 0.75)),
                )
            )

    def _eval_split(
        split_name: str,
        donor: str,
        phrases: tuple[str, ...],
        seed_offset: int,
    ) -> list[EpisodeSpec]:
        specs: list[EpisodeSpec] = []
        n_styles = 2 if smoke else len(STYLE_BUCKETS)
        n_phrases = 5 if smoke else len(phrases)
        for si in range(n_styles):
            style = STYLE_BUCKETS[si]
            for pi in range(n_phrases):
                is_front = pi < (n_phrases // 2)
                el_bucket = "front" if is_front else "desk_view"
                el_deg = (
                    float(rng.uniform(35.0, 55.0)) if is_front else float(rng.uniform(62.0, 82.0))
                )
                specs.append(
                    EpisodeSpec(
                        episode_id=f"{split_name}_m_{donor}_{si}_{pi:03d}",
                        split=split_name,
                        kind="motion",
                        donor=donor,
                        style_bucket=style,
                        text=phrases[pi],
                        seed=seed + seed_offset + si * 1000 + pi,
                        wpm=float(rng.uniform(42.0, 92.0)),
                        blend=float(rng.uniform(0.0, 0.85)),
                        shift=float(rng.uniform(-0.04, 0.04)),
                        elevation_bucket=el_bucket,
                        elevation_deg=el_deg,
                        azimuth_deg=float(rng.uniform(-16.0, 16.0)),
                        camera_distance=float(rng.uniform(0.40, 0.70)),
                    )
                )
        return specs

    val_specs = _eval_split("val", VAL_DONORS[0], VAL_PHRASES, seed_offset=50000)
    test_specs = _eval_split("test", TEST_DONORS[0], TEST_PHRASES, seed_offset=80000)
    return {"train": train_specs, "val": val_specs, "test": test_specs}


def _generate_one_episode(args: tuple[EpisodeSpec, str]) -> dict[str, Any]:
    """Worker function to synthesize and save one episode as .npz."""
    spec, out_dir_str = args
    out_dir = Path(out_dir_str)
    out_path = out_dir / spec.split / f"{spec.episode_id}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    persona_rng = np.random.default_rng(spec.seed)
    persona = sample_persona(
        persona_id=f"{spec.split}_{spec.donor or 'sim'}_{spec.seed}",
        rng=persona_rng,
        style_bucket=spec.style_bucket,
    )
    # Override WPM to match randomized spec range (38..98) and disable unmodeled typos
    object.__setattr__(persona, "wpm", spec.wpm)
    object.__setattr__(persona, "typo_prob", 0.0)

    noise_cfg = CameraNoiseConfig(
        elevation_deg=spec.elevation_deg,
        azimuth_deg=spec.azimuth_deg,
        camera_distance=spec.camera_distance,
        sigma_xy=float(persona_rng.uniform(0.0012, 0.0028)),
        sigma_z=float(persona_rng.uniform(0.0038, 0.0085)),
        frame_dropout_prob=float(persona_rng.uniform(0.0, 0.008)),
        landmark_dropout_prob=float(persona_rng.uniform(0.0, 0.006)),
        handedness_flicker_prob=float(persona_rng.uniform(0.0, 0.003)),
        skip_prob=float(persona_rng.uniform(0.0, 0.004)),
    )

    motion_donor = spec.donor if spec.kind in ("motion", "idle") else None
    if motion_donor is not None:
        from research.typing_motion.synthesis import library

        lib = library(motion_donor)
        ok_fingers = {int(f) for f in lib["finger"][lib["ok"]]}
        # candidates() supports mirroring across hands, so digit is valid if f or 9-f exists.
        donor_supported = tuple((f in ok_fingers) or ((9 - f) in ok_fingers) for f in range(10))
        masked = tuple(
            bool(a and b) for a, b in zip(persona.active_fingers, donor_supported, strict=True)
        )
        if not any(masked):
            masked = donor_supported
        object.__setattr__(persona, "active_fingers", masked)
        # plan_keystrokes uses a fixed 10-finger lookup when style_bucket == "10-finger".
        if persona.style_bucket == "10-finger" and sum(masked) < 10:
            n_act = sum(masked)
            fallback_style = (
                "8-finger"
                if n_act >= 8
                else ("6-finger" if n_act >= 6 else ("4-finger" if n_act >= 4 else "2-finger"))
            )
            object.__setattr__(persona, "style_bucket", fallback_style)

    episode = generate_episode(
        persona=persona,
        text=spec.text,
        seed=spec.seed,
        split="research" if motion_donor else spec.split,
        add_noise=True,
        noise_config=noise_cfg,
        motion=motion_donor,
        blend=spec.blend,
        shift=spec.shift,
    )

    frame_peak = np.array([e.frame_peak for e in episode.key_events], dtype=np.int32)
    token_idx = np.array([TOKEN_TO_KEY_IDX[e.token] for e in episode.key_events], dtype=np.int32)
    finger_id = np.array([e.finger_id for e in episode.key_events], dtype=np.int32)

    np.savez_compressed(
        out_path,
        world_xyz_m=episode.world_xyz_m.astype(np.float32),
        landmarks=episode.landmarks.astype(np.float32),
        hand_present=episode.hand_present.astype(bool),
        frame_peak=frame_peak,
        token_idx=token_idx,
        finger_id=finger_id,
    )

    return {
        "episode_id": spec.episode_id,
        "path": f"{spec.split}/{spec.episode_id}.npz",
        "split": spec.split,
        "kind": spec.kind,
        "donor": spec.donor,
        "style_bucket": spec.style_bucket,
        "elevation_bucket": spec.elevation_bucket,
        "elevation_deg": round(spec.elevation_deg, 2),
        "text": spec.text,
        "num_frames": int(episode.world_xyz_m.shape[0]),
        "num_events": int(len(frame_peak)),
        "wpm": round(spec.wpm, 2),
        "blend": round(spec.blend, 3),
        "shift": round(spec.shift, 4),
    }


def build_episode_splits(
    output_dir: Path | str,
    *,
    smoke: bool = False,
    workers: int = 8,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Generate donor-disjoint train/val/test Motion-Matching episode datasets."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_by_split = _build_episode_specs(smoke=smoke, seed=seed)

    all_tasks: list[tuple[EpisodeSpec, str]] = [
        (spec, str(out_dir)) for specs in specs_by_split.values() for spec in specs
    ]

    records: list[dict[str, Any]] = []
    if workers <= 1:
        for task in all_tasks:
            records.append(_generate_one_episode(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for rec in ex.map(_generate_one_episode, all_tasks, chunksize=8):
                records.append(rec)

    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in records:
        by_split[rec["split"]].append(rec)

    manifest = {
        "credit": CREDIT,
        "license_note": "How We Type derived episodes are CC BY-NC 4.0 research-only.",
        "seed": seed,
        "smoke": smoke,
        "counts": {k: len(v) for k, v in by_split.items()},
        "splits": by_split,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_frame_targets(
    num_frames: int,
    frame_peak: np.ndarray,
    token_idx: np.ndarray,
    finger_id: np.ndarray,
    *,
    tap_sigma: float = 1.0,
    window: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct CTC, Gaussian tap-peak, 10-finger, and 34-key targets."""
    ctc = (token_idx + 1).astype(np.int64)
    tap = np.zeros(num_frames, dtype=np.float32)
    finger = np.full(num_frames, -100, dtype=np.int64)
    key = np.full(num_frames, -100, dtype=np.int64)

    frames = np.arange(num_frames, dtype=np.float32)
    inv_2sig2 = 0.5 / (tap_sigma * tap_sigma)
    for pk, tok, fid in zip(frame_peak, token_idx, finger_id, strict=True):
        pk_i = int(pk)
        if 0 <= pk_i < num_frames:
            lo = max(0, pk_i - 5)
            hi = min(num_frames, pk_i + 6)
            g = np.exp(-((frames[lo:hi] - float(pk_i)) ** 2) * inv_2sig2)
            tap[lo:hi] = np.maximum(tap[lo:hi], g)
        wlo = max(0, pk_i - window)
        whi = min(num_frames, pk_i + window + 1)
        finger[wlo:whi] = int(fid)
        key[wlo:whi] = int(tok)

    return ctc, tap, finger, key


def _project_and_extract_one(
    args: tuple[str, dict[str, Any], int, bool, int],
) -> dict[str, Any]:
    """Worker to project one episode view and extract 495-dim features into RAM."""
    data_dir_str, rec, view_seed, reproject, max_frames = args
    npz_path = Path(data_dir_str) / rec["path"]
    with np.load(npz_path, allow_pickle=False) as d:
        world = d["world_xyz_m"]
        landmarks = d["landmarks"]
        hand_present = d["hand_present"]
        frame_peak = d["frame_peak"]
        token_idx = d["token_idx"]
        finger_id = d["finger_id"]

    if reproject:
        rng = np.random.default_rng(view_seed)
        cfg = CameraNoiseConfig(
            elevation_deg=float(rng.uniform(30.0, 84.0)),
            azimuth_deg=float(rng.uniform(-20.0, 20.0)),
            camera_distance=float(rng.uniform(0.35, 0.75)),
            sigma_xy=float(rng.uniform(0.0010, 0.0032)),
            sigma_z=float(rng.uniform(0.0035, 0.0095)),
            frame_dropout_prob=float(rng.uniform(0.0, 0.010)),
            landmark_dropout_prob=float(rng.uniform(0.0, 0.008)),
            handedness_flicker_prob=float(rng.uniform(0.0, 0.004)),
            skip_prob=float(rng.uniform(0.0, 0.005)),
        )
        base_present = np.ones((world.shape[0], 2), dtype=bool)
        landmarks, hand_present, _, _ = observe(world, base_present, rng, cfg)
        # Random depth-scale jitter matching front vs warped Desk View cameras
        z_scale = float(rng.uniform(0.35, 1.35))
        landmarks = landmarks.copy()
        landmarks[..., 2] = landmarks[..., 2] * z_scale
        # 50% random 180° in-plane image rotation
        if rng.random() < 0.5:
            landmarks[..., 0] = 1.0 - landmarks[..., 0]
            landmarks[..., 1] = 1.0 - landmarks[..., 1]

    if landmarks.shape[0] > max_frames:
        landmarks = landmarks[:max_frames]
        hand_present = hand_present[:max_frames]
        keep = frame_peak < max_frames
        frame_peak = frame_peak[keep]
        token_idx = token_idx[keep]
        finger_id = finger_id[keep]

    feats = extract_motion_features(landmarks, hand_present)
    ctc, tap, finger, key = build_frame_targets(
        num_frames=feats.shape[0],
        frame_peak=frame_peak,
        token_idx=token_idx,
        finger_id=finger_id,
    )
    return {
        "features": feats.astype(np.float16),
        "ctc_targets": ctc,
        "tap_targets": tap.astype(np.float16),
        "finger_targets": finger,
        "key_targets": key,
        "frame_peak": frame_peak,
        "token_idx": token_idx,
        "finger_id": finger_id,
        "text": rec["text"],
        "kind": rec["kind"],
        "style_bucket": rec["style_bucket"],
        "elevation_bucket": rec["elevation_bucket"],
    }


def precompute_projected_views(
    data_dir: Path | str,
    split: str,
    *,
    views_per_episode: int = 3,
    workers: int = 8,
    seed: int = 20261221,
    reproject: bool = True,
    max_frames: int = 960,
) -> list[dict[str, Any]]:
    """Pre-extract projected 495-dim feature views into RAM using ProcessPoolExecutor."""
    d_path = Path(data_dir)
    manifest = json.loads((d_path / "manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["splits"][split]

    tasks: list[tuple[str, dict[str, Any], int, bool, int]] = []
    for vi in range(views_per_episode):
        for ri, rec in enumerate(records):
            v_seed = seed + vi * 100_003 + ri * 997
            tasks.append((str(d_path), rec, v_seed, reproject, max_frames))

    if workers <= 1:
        return [_project_and_extract_one(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_project_and_extract_one, tasks, chunksize=16))


class PrecomputedMotionDataset(Dataset):
    """Fast in-RAM PyTorch Dataset over pre-extracted feature views."""

    def __init__(self, items: list[dict[str, Any]], *, feat_noise_std: float = 0.0) -> None:
        self.items = items
        self.feat_noise_std = float(feat_noise_std)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        it = self.items[idx]
        feats = torch.from_numpy(it["features"].astype(np.float32))
        if self.feat_noise_std > 0.0:
            feats = feats + torch.randn_like(feats) * self.feat_noise_std
        ctc_t = torch.from_numpy(it["ctc_targets"])
        return {
            "features": feats,
            "length": int(feats.shape[0]),
            "ctc_targets": ctc_t,
            "ctc_length": int(ctc_t.shape[0]),
            "tap_targets": torch.from_numpy(it["tap_targets"].astype(np.float32)),
            "finger_targets": torch.from_numpy(it["finger_targets"]),
            "key_targets": torch.from_numpy(it["key_targets"]),
            "text": it["text"],
            "style_bucket": it["style_bucket"],
            "elevation_bucket": it["elevation_bucket"],
        }


class MotionTypingDataset(Dataset):
    """PyTorch Dataset returning causal 495-dim features and multi-task targets."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str,
        *,
        reproject: bool = False,
        seed: int = 0,
        max_frames: int = 960,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.reproject = reproject
        self.seed = seed
        self.max_frames = max_frames
        manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.records: list[dict[str, Any]] = manifest["splits"][split]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        npz_path = self.data_dir / rec["path"]
        with np.load(npz_path, allow_pickle=False) as d:
            world = d["world_xyz_m"]
            landmarks = d["landmarks"]
            hand_present = d["hand_present"]
            frame_peak = d["frame_peak"]
            token_idx = d["token_idx"]
            finger_id = d["finger_id"]

        if self.reproject:
            rng = np.random.default_rng(self.seed + idx * 997 + int(torch.randint(0, 10**6, (1,))))
            cfg = CameraNoiseConfig(
                elevation_deg=float(rng.uniform(30.0, 84.0)),
                azimuth_deg=float(rng.uniform(-20.0, 20.0)),
                camera_distance=float(rng.uniform(0.35, 0.75)),
                sigma_xy=float(rng.uniform(0.0010, 0.0032)),
                sigma_z=float(rng.uniform(0.0035, 0.0095)),
                frame_dropout_prob=float(rng.uniform(0.0, 0.010)),
                landmark_dropout_prob=float(rng.uniform(0.0, 0.008)),
                handedness_flicker_prob=float(rng.uniform(0.0, 0.004)),
                skip_prob=float(rng.uniform(0.0, 0.005)),
            )
            # Re-project all-present baseline world pose with depth-scale and 180° aug
            base_present = np.ones((world.shape[0], 2), dtype=bool)
            landmarks, hand_present, _, _ = observe(world, base_present, rng, cfg)
            z_scale = float(rng.uniform(0.35, 1.35))
            landmarks = landmarks.copy()
            landmarks[..., 2] = landmarks[..., 2] * z_scale
            if rng.random() < 0.5:
                landmarks[..., 0] = 1.0 - landmarks[..., 0]
                landmarks[..., 1] = 1.0 - landmarks[..., 1]

        if landmarks.shape[0] > self.max_frames:
            landmarks = landmarks[: self.max_frames]
            hand_present = hand_present[: self.max_frames]
            keep = frame_peak < self.max_frames
            frame_peak = frame_peak[keep]
            token_idx = token_idx[keep]
            finger_id = finger_id[keep]

        feats = extract_motion_features(landmarks, hand_present)
        ctc, tap, finger, key = build_frame_targets(
            feats.shape[0],
            frame_peak,
            token_idx,
            finger_id,
        )
        return {
            "features": torch.from_numpy(feats),
            "length": feats.shape[0],
            "ctc_targets": torch.from_numpy(ctc),
            "ctc_length": int(ctc.shape[0]),
            "tap_targets": torch.from_numpy(tap),
            "finger_targets": torch.from_numpy(finger),
            "key_targets": torch.from_numpy(key),
            "record": rec,
        }


def collate_motion_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length sequences in a batch."""
    bsz = len(batch)
    max_t = max(item["length"] for item in batch)
    feat_dim = batch[0]["features"].shape[-1]

    features = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)
    lengths = torch.empty(bsz, dtype=torch.long)
    tap_targets = torch.zeros((bsz, max_t), dtype=torch.float32)
    finger_targets = torch.full((bsz, max_t), -100, dtype=torch.long)
    key_targets = torch.full((bsz, max_t), -100, dtype=torch.long)
    ctc_list: list[torch.Tensor] = []
    ctc_lengths = torch.empty(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        t_len = item["length"]
        features[i, :t_len] = item["features"]
        lengths[i] = t_len
        tap_targets[i, :t_len] = item["tap_targets"]
        finger_targets[i, :t_len] = item["finger_targets"]
        key_targets[i, :t_len] = item["key_targets"]
        ctc_list.append(item["ctc_targets"])
        ctc_lengths[i] = item["ctc_length"]

    ctc_targets = torch.cat(ctc_list, dim=0) if ctc_list else torch.empty(0, dtype=torch.long)
    return {
        "features": features,
        "lengths": lengths,
        "tap_targets": tap_targets,
        "finger_targets": finger_targets,
        "key_targets": key_targets,
        "ctc_targets": ctc_targets,
        "ctc_lengths": ctc_lengths,
    }
