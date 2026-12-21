"""Unit tests and CPU throughput smoke benchmark for research.sim_v1."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from research.sim_v1.dataset import generate_dataset, generate_episode
from research.sim_v1.features import extract_canonical_features
from research.sim_v1.hand_model import BONE_EDGES, HandSkeleton
from research.sim_v1.keyboard import VirtualKeyboard, apply_backspaces
from research.sim_v1.noise import CameraNoiseConfig
from research.sim_v1.persona import TypingPersona, sample_persona


def test_determinism_with_fixed_seeds() -> None:
    rng1 = np.random.default_rng(777)
    rng2 = np.random.default_rng(777)
    p1 = sample_persona("det_p", rng1, style_bucket="10-finger")
    p2 = sample_persona("det_p", rng2, style_bucket="10-finger")

    ep1 = generate_episode(p1, "the quick brown fox.", seed=999, split="train", add_noise=True)
    ep2 = generate_episode(p2, "the quick brown fox.", seed=999, split="train", add_noise=True)

    np.testing.assert_array_equal(ep1.landmarks, ep2.landmarks)
    np.testing.assert_array_equal(ep1.hand_present, ep2.hand_present)
    assert ep1.key_events == ep2.key_events


def test_anatomical_bone_length_stability() -> None:
    rng = np.random.default_rng(101)
    persona = sample_persona("bone_p", rng, style_bucket="10-finger")
    ep = generate_episode(persona, "pack my box with five dozen jugs!", seed=202, add_noise=False)

    skel_L = HandSkeleton(hand_id=0, palm_width=persona.palm_width)
    skel_R = HandSkeleton(hand_id=1, palm_width=persona.palm_width)
    expected_L = skel_L.canonical_bone_lengths()
    expected_R = skel_R.canonical_bone_lengths()

    for t in range(ep.landmarks.shape[0]):
        for edge_idx, (a, b) in enumerate(BONE_EDGES):
            len_L = float(np.linalg.norm(ep.landmarks[t, 0, b] - ep.landmarks[t, 0, a]))
            len_R = float(np.linalg.norm(ep.landmarks[t, 1, b] - ep.landmarks[t, 1, a]))
            assert abs(len_L - expected_L[edge_idx]) < 1e-4
            assert abs(len_R - expected_R[edge_idx]) < 1e-4


def test_strict_active_finger_mask_compliance() -> None:
    rng = np.random.default_rng(303)
    for idx in range(5):
        persona = sample_persona(f"six_{idx}", rng, style_bucket="6-finger")
        assert sum(persona.active_fingers) == 6
        ep = generate_episode(
            persona,
            "sphinx of black quartz, judge my vow!",
            seed=400 + idx,
            add_noise=False,
        )
        disabled = {f for f, active in enumerate(persona.active_fingers) if not active}
        for ev in ep.key_events:
            assert ev.finger_id not in disabled
            assert persona.active_fingers[ev.finger_id] is True


def test_coarticulation_and_rollover_timing_validity() -> None:
    rng = np.random.default_rng(505)
    base = sample_persona("roll_p", rng, style_bucket="10-finger")
    fast_rollover_persona = TypingPersona(
        persona_id=base.persona_id,
        style_bucket=base.style_bucket,
        active_fingers=base.active_fingers,
        palm_width=base.palm_width,
        wpm=105.0,
        iki_sigma=0.22,
        rollover_ratio=0.50,
        anticipation_sec=0.12,
        hover_height=base.hover_height,
        typo_prob=0.0,
        surface_drift_rate=base.surface_drift_rate,
        tap_jitter_std=base.tap_jitter_std,
        keyboard_transform=base.keyboard_transform,
    )
    ep = generate_episode(
        fast_rollover_persona,
        "the quick brown fox jumps over the lazy dog.",
        seed=606,
        add_noise=False,
    )

    rollover_count = 0
    for i, ev in enumerate(ep.key_events):
        assert ev.frame_press < ev.frame_release
        if i > 0:
            prev = ep.key_events[i - 1]
            assert ev.frame_press > prev.frame_press
            if ev.finger_id != prev.finger_id and ev.frame_press < prev.frame_release:
                rollover_count += 1

    assert rollover_count > 0


def test_key_events_backspace_alignment_with_target_text() -> None:
    rng = np.random.default_rng(707)
    base = sample_persona("typo_p", rng, style_bucket="8-finger")
    # Force high typo probability to exercise Backspace correction paths thoroughly
    typo_persona = TypingPersona(
        persona_id=base.persona_id,
        style_bucket=base.style_bucket,
        active_fingers=base.active_fingers,
        palm_width=base.palm_width,
        wpm=base.wpm,
        iki_sigma=base.iki_sigma,
        rollover_ratio=base.rollover_ratio,
        anticipation_sec=base.anticipation_sec,
        hover_height=base.hover_height,
        typo_prob=0.25,
        surface_drift_rate=base.surface_drift_rate,
        tap_jitter_std=base.tap_jitter_std,
        keyboard_transform=VirtualKeyboard.sample_transform(rng),
    )
    target = "wait - did you see the red fox, or not?"
    ep = generate_episode(typo_persona, target, seed=808, add_noise=False)

    tokens = [ev.token for ev in ep.key_events]
    assert "backspace" in tokens
    assert apply_backspaces(tokens) == target


def test_persona_disjoint_split_integrity(tmp_path: Path) -> None:
    manifest = generate_dataset(
        out_dir=tmp_path,
        num_personas=12,
        episodes_per_persona=2,
        seed=909,
        add_noise=True,
    )
    assert len(manifest) == 24

    personas_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row in manifest:
        split = str(row["split"])
        pid = str(row["persona_id"])
        personas_by_split[split].add(pid)

        npz_data = np.load(tmp_path / str(row["npz"]))
        assert npz_data["landmarks"].dtype == np.float32
        assert npz_data["landmarks"].ndim == 4
        assert npz_data["landmarks"].shape[1:] == (2, 21, 3)
        assert npz_data["hand_present"].dtype == bool

        meta = json.loads((tmp_path / str(row["json"])).read_text(encoding="utf-8"))
        assert meta["fps"] == 60
        assert meta["split"] == split
        assert meta["persona_id"] == pid

    assert personas_by_split["train"]
    assert personas_by_split["val"]
    assert personas_by_split["test"]
    assert personas_by_split["train"].isdisjoint(personas_by_split["val"])
    assert personas_by_split["train"].isdisjoint(personas_by_split["test"])
    assert personas_by_split["val"].isdisjoint(personas_by_split["test"])


def test_canonical_features_shape_and_dropout_safety() -> None:
    rng = np.random.default_rng(1111)
    persona = sample_persona("feat_p", rng, style_bucket="4-finger")
    heavy_dropout = CameraNoiseConfig(
        elevation_deg=45.0,
        azimuth_deg=5.0,
        camera_distance=0.55,
        sigma_xy=0.002,
        sigma_z=0.006,
        frame_dropout_prob=0.10,
        landmark_dropout_prob=0.15,
        handedness_flicker_prob=0.02,
    )
    ep = generate_episode(
        persona,
        "how vexingly quick daft zebras jump?",
        seed=1212,
        add_noise=True,
        noise_config=heavy_dropout,
    )

    # Also inject explicit NaN and Inf to verify complete robustness
    corrupted = ep.landmarks.copy()
    corrupted[0, 0, 8, :] = np.nan
    corrupted[2, 1, 0, :] = np.inf

    feats = extract_canonical_features(corrupted, ep.hand_present, fps=60.0)
    t_len = ep.landmarks.shape[0]
    assert feats.pos.shape == (t_len, 2, 21, 3)
    assert feats.vel.shape == (t_len, 2, 21, 3)
    assert feats.acc.shape == (t_len, 2, 21, 3)
    assert feats.stacked.shape == (t_len, 2, 21, 9)

    assert np.all(np.isfinite(feats.pos))
    assert np.all(np.isfinite(feats.vel))
    assert np.all(np.isfinite(feats.acc))
    assert np.all(np.isfinite(feats.stacked))


def test_cpu_throughput_smoke_benchmark() -> None:
    rng = np.random.default_rng(2026)
    personas = [sample_persona(f"bench_{i}", rng) for i in range(4)]
    text = "the quick brown fox jumps over the lazy dog."

    t0 = time.perf_counter()
    for i in range(20):
        ep = generate_episode(personas[i % 4], text=text, seed=3000 + i, add_noise=True)
        _ = extract_canonical_features(ep.landmarks, ep.hand_present, fps=60.0)
    elapsed = time.perf_counter() - t0
    eps_per_sec = 20.0 / max(elapsed, 1e-6)
    print(
        f"\n[sim_v1 throughput] 20 episodes + features in {elapsed:.3f}s ({eps_per_sec:.2f} ep/s)"
    )
    assert eps_per_sec > 1.0
