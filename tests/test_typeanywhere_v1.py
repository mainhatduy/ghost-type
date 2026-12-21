"""Unit and integration tests for research/typeanywhere_v1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig

from research.sim_v1.dataset import generate_episode
from research.sim_v1.persona import sample_persona
from research.typeanywhere_v1.contextual_decoder import (
    MotionBertForTyping,
    build_prefix_ids,
)
from research.typeanywhere_v1.corpus import (
    TEST_DONORS,
    TEST_PHRASES,
    TRAIN_DONORS,
    TRAIN_PHRASES,
    VAL_DONORS,
    VAL_PHRASES,
    forbidden_fivegrams,
    is_lm_phrase_allowed,
    validate_no_leakage,
)
from research.typeanywhere_v1.dataset import NUM_PRINTABLE_CLASSES
from research.typeanywhere_v1.evaluate import compute_cer, compute_wer, greedy_ctc_decode
from research.typeanywhere_v1.features import (
    FEATURE_DIM,
    MIDDLE_MCP,
    WRIST,
    PalmInvariantMotionFeatures,
    _palm_basis_from_hand,
    extract_motion_features,
    to_isotropic,
)
from research.typeanywhere_v1.motion_model import CausalMotionConformer
from research.typeanywhere_v1.pipeline import DEFAULT_MODEL_DIR, GhostTypeNeuralDecoder


def _synthetic_hand_sequence(num_frames: int = 32, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Build a smooth two-hand synthetic sequence in normalized image coords."""
    rng = np.random.default_rng(seed)
    base_l = np.zeros((21, 3), dtype=np.float32)
    base_l[0] = [0.35, 0.65, 0.0]
    base_l[5] = [0.40, 0.50, 0.0]  # INDEX_MCP
    base_l[9] = [0.36, 0.48, 0.0]  # MIDDLE_MCP
    base_l[13] = [0.32, 0.50, 0.0]
    base_l[17] = [0.28, 0.54, 0.0]  # PINKY_MCP
    for d in range(5):
        mcp_idx = 1 + 4 * d
        if d == 0:
            base_l[1] = [0.39, 0.61, 0.0]
            base_l[2] = [0.42, 0.58, 0.0]
            base_l[3] = [0.44, 0.55, 0.0]
            base_l[4] = [0.46, 0.53, -0.01]
        else:
            p = base_l[mcp_idx]
            for s in range(1, 4):
                base_l[mcp_idx + s] = p + np.array([0.0, -0.03 * s, -0.005 * s], dtype=np.float32)

    base_r = base_l.copy()
    base_r[:, 0] = 1.0 - base_r[:, 0]

    seq = np.zeros((num_frames, 2, 21, 3), dtype=np.float32)
    present = np.ones((num_frames, 2), dtype=bool)
    for t in range(num_frames):
        drift = np.array([0.002 * np.sin(t * 0.2), 0.001 * np.cos(t * 0.15), 0.0], dtype=np.float32)
        jitter = rng.normal(0.0, 0.0005, size=(21, 3)).astype(np.float32)
        seq[t, 0] = base_l + drift + jitter
        seq[t, 1] = base_r - drift + jitter
        # Simulate index finger downward tap
        tap = -0.025 * np.exp(-0.5 * ((t - 15) / 2.0) ** 2)
        seq[t, 0, 8, 2] += tap
        seq[t, 1, 8, 2] += tap * 0.5
    return seq, present


def test_corpus_zero_leakage_and_lm_filter() -> None:
    validate_no_leakage()
    assert set(TRAIN_DONORS).isdisjoint(VAL_DONORS)
    assert set(TRAIN_DONORS).isdisjoint(TEST_DONORS)
    assert set(VAL_DONORS).isdisjoint(TEST_DONORS)
    assert len(TRAIN_PHRASES) >= 180
    assert len(VAL_PHRASES) == 50
    assert len(TEST_PHRASES) == 50

    blocked_phrases, blocked_5 = forbidden_fivegrams()
    assert not is_lm_phrase_allowed(VAL_PHRASES[0], blocked_phrases, blocked_5)
    assert not is_lm_phrase_allowed(TEST_PHRASES[0], blocked_phrases, blocked_5)
    assert not is_lm_phrase_allowed(
        "extra morning frost covered every blade of grass today.",
        blocked_phrases,
        blocked_5,
    )
    assert is_lm_phrase_allowed("we enjoy building quiet open tools.", blocked_phrases, blocked_5)


def test_features_batch_vs_streaming_parity() -> None:
    landmarks, present = _synthetic_hand_sequence(num_frames=36)
    batch = extract_motion_features(landmarks, present)
    assert batch.shape == (36, FEATURE_DIM)
    assert np.isfinite(batch).all()

    extractor = PalmInvariantMotionFeatures()
    streamed = np.stack([extractor.step(landmarks[t], present[t]) for t in range(36)], axis=0)
    np.testing.assert_allclose(streamed, batch, atol=1e-5, rtol=0.0)


def test_features_translation_and_180_rotation_invariance() -> None:
    landmarks_f32, present = _synthetic_hand_sequence(num_frames=24)
    # Use float64 before transforming so float32 rounding isn't amplified by fps^2 = 3600.
    landmarks = landmarks_f32.astype(np.float64)
    base = extract_motion_features(landmarks, present)

    # Pure 2D table translation in normalized image coordinates
    shifted_lm = landmarks.copy()
    shifted_lm[..., 0] += 0.17
    shifted_lm[..., 1] -= 0.11
    shifted = extract_motion_features(shifted_lm, present)
    np.testing.assert_allclose(shifted, base, atol=1e-4, rtol=1e-4)

    # Exact 180-degree rotation around image center (0.5, 0.5)
    rot_lm = landmarks.copy()
    rot_lm[..., 0] = 1.0 - rot_lm[..., 0]
    rot_lm[..., 1] = 1.0 - rot_lm[..., 1]
    rotated = extract_motion_features(rot_lm, present)
    np.testing.assert_allclose(rotated, base, atol=1e-4, rtol=1e-4)


def test_palm_basis_ey_positive_on_both_hands() -> None:
    landmarks, _ = _synthetic_hand_sequence(num_frames=1)
    hands_iso = to_isotropic(landmarks[0], aspect_ratio=16.0 / 9.0)
    for slot in (0, 1):
        hand = hands_iso[slot]
        basis, scale = _palm_basis_from_hand(hand, hand_slot=slot)
        assert scale > 0.0
        vec_y = hand[MIDDLE_MCP] - hand[WRIST]
        assert float(np.dot(basis[1], vec_y)) > 0.0
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-5)


def test_features_noisy_episode_unit_scale_and_parity() -> None:
    assert FEATURE_DIM == 665
    rng = np.random.default_rng(123)
    persona = sample_persona("scale_check", rng, style_bucket="10-finger")
    ep = generate_episode(persona=persona, text="hello world", seed=123, add_noise=True)
    batch = extract_motion_features(ep.landmarks, ep.hand_present)
    assert batch.shape[1] == 665
    assert np.isfinite(batch).all()
    std_val = float(batch.std())
    assert 0.1 < std_val < 2.0, f"Unexpected feature std={std_val}"

    extractor = PalmInvariantMotionFeatures()
    streamed = np.stack(
        [extractor.step(ep.landmarks[t], ep.hand_present[t]) for t in range(ep.landmarks.shape[0])],
        axis=0,
    )
    np.testing.assert_allclose(streamed, batch, atol=1e-5, rtol=0.0)


def test_causal_motion_conformer_streaming_parity() -> None:
    torch.manual_seed(0)
    model = CausalMotionConformer(
        d_model=224,
        n_layers=6,
        n_heads=7,
        attn_window=96,
        conv_kernel=9,
        ffn_expansion=3,
        dropout=0.0,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    assert 4_000_000 <= n_params <= 7_000_000
    assert "finger_tap_logits" in model(torch.randn(1, 8, FEATURE_DIM))

    x = torch.randn(1, 28, FEATURE_DIM)
    with torch.no_grad():
        batch_out = model(x)
        state = model.init_state(batch_size=1)
        step_ctc, step_tap, step_f, step_k = [], [], [], []
        for t in range(x.shape[1]):
            o, state = model.step(x[:, t], state)
            step_ctc.append(o["ctc_logits"])
            step_tap.append(o["tap_logits"])
            step_f.append(o["finger_logits"])
            step_k.append(o["key_logits"])

    torch.testing.assert_close(
        torch.stack(step_ctc, dim=1), batch_out["ctc_logits"], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        torch.stack(step_tap, dim=1), batch_out["tap_logits"], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        torch.stack(step_f, dim=1), batch_out["finger_logits"], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        torch.stack(step_k, dim=1), batch_out["key_logits"], atol=1e-5, rtol=1e-4
    )


def test_motion_bert_for_typing_tiny_and_candidates() -> None:
    cfg = BertConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    model = MotionBertForTyping(bert_config=cfg)
    model.eval()

    prefix_ids = build_prefix_ids(None, "")
    fp = np.full((6, 10), 0.1, dtype=np.float32)
    kp = np.full((6, NUM_PRINTABLE_CLASSES), 1.0 / NUM_PRINTABLE_CLASSES, dtype=np.float32)
    cands = model.decode_candidates(prefix_ids, fp, kp, top_k=3)
    assert 1 <= len(cands) <= 3
    assert all(len(c) == 6 for c in cands)

    # key_gate=0.0 must completely zero out key_adapter regardless of log_key_probs
    p_t = torch.tensor([prefix_ids], dtype=torch.long)
    p_m = torch.ones_like(p_t)
    fp_t = torch.from_numpy(fp).unsqueeze(0)
    t_m = torch.ones((1, 6), dtype=torch.long)
    lkp_a = torch.randn((1, 6, NUM_PRINTABLE_CLASSES))
    lkp_b = torch.randn((1, 6, NUM_PRINTABLE_CLASSES)) * 5.0
    out_a = model(p_t, p_m, fp_t, lkp_a, t_m, key_gate=0.0)
    out_b = model(p_t, p_m, fp_t, lkp_b, t_m, key_gate=0.0)
    torch.testing.assert_close(out_a, out_b, atol=1e-6, rtol=0.0)


def test_metrics_and_ctc_decode() -> None:
    assert compute_cer("hello", "hello") == 0.0
    assert compute_wer("hello world", "hello there") == pytest.approx(0.5)
    # blank=0, 'a'=1, 'b'=2, 'space'=27
    logits = np.full((5, 35), -5.0, dtype=np.float32)
    logits[0, 1] = 5.0
    logits[1, 1] = 5.0
    logits[2, 0] = 5.0
    logits[3, 27] = 5.0
    logits[4, 2] = 5.0
    assert greedy_ctc_decode(logits) == "a b"


def test_word_lattice_lexicon_and_drift_recovery() -> None:
    from research.typeanywhere_v1.dataset import PRINTABLE_TOKENS
    from research.typeanywhere_v1.word_lattice_decoder import (
        LatticeConfig,
        WordLatticeLMDecoder,
        build_english_lexicon,
        estimate_style_strictness,
    )

    lex = build_english_lexicon(15_000)
    assert len(lex) >= 14_000
    one_char_words = [w for w in lex.buckets[1].words if w.isalpha()]
    assert set(one_char_words) == {"a", "i"}
    for contraction in ("don't", "i'm", "can't", "it's", "that's"):
        assert contraction in lex.word_freqs
    # Strict 2-letter English filter rejects foreign web-scrape tokens & Roman numerals
    for junk in ("es", "de", "re", "la", "le", "el", "en", "et", "un", "al", "ii", "iii"):
        assert junk not in lex.word_freqs

    # Style-adaptive strictness: 10-finger (outer fingers used) > 2-finger (index only)
    fp_10 = np.full((20, 10), 0.1, dtype=np.float32)
    fp_2 = np.zeros((20, 10), dtype=np.float32)
    fp_2[:, 3] = 0.5
    fp_2[:, 6] = 0.5
    assert estimate_style_strictness(fp_10) > 0.70
    assert estimate_style_strictness(fp_2) == pytest.approx(0.10)

    # Exact +1 key-pitch right shift: intended "that would great" -> observed "yjsy epilf htrsy"
    tok_to_idx = {t: i for i, t in enumerate(PRINTABLE_TOKENS)}
    intended = "that would great"
    observed = "yjsy epilf htrsy"
    k_len = len(observed)
    kp = np.full((k_len, NUM_PRINTABLE_CLASSES), 0.002, dtype=np.float32)
    efp = np.zeros((k_len, 10), dtype=np.float32)
    tp = np.full(k_len, 0.85, dtype=np.float32)
    for k, (orig, ch) in enumerate(zip(intended, observed, strict=True)):
        idx = tok_to_idx["space" if ch == " " else ch]
        kp[k, idx] = 0.90
        kp[k] /= kp[k].sum()
        if orig == " ":
            efp[k, 5] = 0.95
        elif orig in "qwertasdfgzxcvb":
            efp[k, 3] = 0.90
        else:
            efp[k, 6] = 0.90
        efp[k] /= efp[k].sum()

    dec = WordLatticeLMDecoder(
        cfg=LatticeConfig(lexicon_size=15_000, enable_drift=True, enable_ctc_rescore=False),
        lexicon=lex,
        load_lm=False,
    )
    res_no_drift = dec.decode(kp, efp, tp, enable_drift=False, top_k=1)
    res_drift = dec.decode(kp, efp, tp, enable_drift=True, top_k=1)
    assert res_drift["delta_l"][0] > 0.0 or res_drift["delta_r"][0] > 0.0
    assert res_drift["text"] == intended
    cer_no = compute_cer(res_no_drift["text"], intended)
    cer_dr = compute_cer(res_drift["text"], intended)
    assert cer_dr < cer_no

    # Symmetric shift kernel: (0, 0) uses same Gaussian smoothing as non-zero shift
    from research.typeanywhere_v1.word_lattice_decoder import compute_shifted_key_log_probs

    lp_zero = compute_shifted_key_log_probs(kp, efp, (0.0, 0.0), (0.0, 0.0), sigma_key=0.60)
    lp_blend_ignored = compute_shifted_key_log_probs(
        kp, efp, (0.0, 0.0), (0.0, 0.0), sigma_key=0.60, delta_zero_blend=0.99
    )
    np.testing.assert_allclose(lp_zero, lp_blend_ignored, atol=1e-6)


def test_retroactive_three_word_sliding_window() -> None:
    from research.typeanywhere_v1.dataset import PRINTABLE_TOKENS
    from research.typeanywhere_v1.pipeline import TapEvent
    from research.typeanywhere_v1.word_lattice_decoder import (
        LatticeConfig,
        WordLatticeLMDecoder,
        build_english_lexicon,
    )

    tok_to_idx = {t: i for i, t in enumerate(PRINTABLE_TOKENS)}
    lex = build_english_lexicon(15_000)
    lat = WordLatticeLMDecoder(
        cfg=LatticeConfig(lexicon_size=15_000, enable_drift=False, enable_ctc_rescore=False),
        lexicon=lex,
        load_lm=False,
    )
    mm = CausalMotionConformer(d_model=64, n_layers=1, n_heads=4, ffn_expansion=2)
    decoder = GhostTypeNeuralDecoder(mm, lat, max_editable_words=3)

    phrase = "i am on my way"
    for idx, ch in enumerate(phrase):
        kp = np.full(NUM_PRINTABLE_CLASSES, 0.002, dtype=np.float32)
        t_idx = tok_to_idx["space" if ch == " " else ch]
        kp[t_idx] = 0.92
        kp /= kp.sum()
        efp = np.zeros(10, dtype=np.float32)
        efp[5 if ch == " " else (3 if ch in "qwertasdfgzxcvb" else 6)] = 0.95
        efp /= efp.sum()
        decoder.tap_buffer.append(
            TapEvent(
                frame=idx * 6,
                timestamp_s=idx * 0.1,
                finger_id=int(np.argmax(efp)),
                finger_name="test",
                tap_prob=0.9,
                finger_probs=efp,
                key_probs_33=kp,
                raw_token="space" if ch == " " else ch,
                dt_frames=6.0,
            )
        )
    decoder._frame_idx = len(phrase) * 6 + 1
    decoder._redecode_compose()
    # 5 words entered -> oldest 2 frozen into committed_text, last 3 remain editable
    assert len(decoder.compose_text.split()) <= 3
    assert len(decoder.committed_text.split()) >= 2
    full = f"{decoder.committed_text} {decoder.compose_text}".strip()
    assert full == phrase


def test_hwt_240_to_60_decimation_helper() -> None:
    from research.typeanywhere_v1.evaluate import _hwt_240_to_60_phrase

    t240 = 400
    world = np.zeros((t240, 2, 21, 3), dtype=np.float32)
    # Create a clear bottom-of-stroke dip at frame 100 on R_INDEX tip (hand=1, tip=8)
    world[:, 1, 8, 2] = 0.05
    world[100, 1, 8, 2] = -0.02
    valid = np.ones((t240, 2, 21), dtype=bool)
    frames = np.array([104, 200], dtype=np.int32)
    fingers = np.array([6, 6], dtype=np.int32)
    ph = _hwt_240_to_60_phrase(world, valid, frames, fingers, [0, 1], pad_240=48)
    assert ph is not None
    # f_start = 104 - 48 = 56; peak_240 = 100 - 56 = 44 -> round(44 / 4) = 11
    assert ph["gt_peaks"][0] == 11
    assert ph["world"].shape[0] == (248 - 56) // 4


def test_local_checkpoint_end_to_end_if_present() -> None:
    ckpt_path = DEFAULT_MODEL_DIR / "motion_conformer.pt"
    if not ckpt_path.exists():
        pytest.skip(f"Trained checkpoint not downloaded yet at {ckpt_path}")

    decoder = GhostTypeNeuralDecoder.from_checkpoint_dir(DEFAULT_MODEL_DIR, device="cpu")
    ref_npz = Path("outputs/reference/106194.npz")
    if ref_npz.exists():
        rng = np.random.default_rng(7)
        persona = sample_persona("test_local_val", rng, style_bucket="8-finger")
        ep = generate_episode(
            persona=persona,
            text="hello world",
            seed=7,
            split="research",
            add_noise=True,
            motion="106194",
        )
        landmarks, present = ep.landmarks[:120], ep.hand_present[:120]
    else:
        landmarks, present = _synthetic_hand_sequence(num_frames=60)

    for t in range(landmarks.shape[0]):
        res = decoder.step(landmarks[t], present[t])
        assert res.latency_ms >= 0.0
        assert isinstance(res.compose_text, str)
        assert isinstance(res.committed_text, str)


def test_desk_splay_features_v23() -> None:
    from research.typeanywhere_v1.features import (
        BASE_FEATURE_DIM,
        DESK_SPLAY_DIM,
        FEATURE_DIM,
        PalmInvariantMotionFeatures,
    )

    assert FEATURE_DIM == BASE_FEATURE_DIM + DESK_SPLAY_DIM
    lm, pres = _synthetic_hand_sequence(num_frames=32)

    ext_v23 = PalmInvariantMotionFeatures(include_desk_splay=True)
    f_batch = ext_v23.extract(lm, pres)
    assert f_batch.shape == (32, FEATURE_DIM)
    assert np.all(np.isfinite(f_batch))

    # Backward compatibility with v2.2 621-dim checkpoints
    ext_v22 = PalmInvariantMotionFeatures(include_desk_splay=False)
    f_v22 = ext_v22.extract(lm, pres)
    assert f_v22.shape == (32, BASE_FEATURE_DIM)
    np.testing.assert_allclose(f_batch[:, :BASE_FEATURE_DIM], f_v22, atol=1e-6)

    # Batch vs streaming parity for v2.3 features
    ext_stream = PalmInvariantMotionFeatures(include_desk_splay=True)
    f_stream = np.stack([ext_stream.step(lm[t], pres[t]) for t in range(32)], axis=0)
    np.testing.assert_allclose(f_batch, f_stream, atol=1e-5)

    # 2D translation and 180-degree rotation invariance on desk-splay tail features
    lm_shift = lm.copy()
    lm_shift[..., 0] += 0.07
    lm_shift[..., 1] -= 0.04
    f_shift = ext_v23.extract(lm_shift, pres)
    np.testing.assert_allclose(f_batch, f_shift, atol=1e-4)

    lm_rot = lm.copy()
    lm_rot[..., 0] = 1.0 - lm_rot[..., 0]
    lm_rot[..., 1] = 1.0 - lm_rot[..., 1]
    f_rot = ext_v23.extract(lm_rot, pres)
    np.testing.assert_allclose(f_batch, f_rot, atol=1e-4)


def test_v23_world_aug_and_keystone() -> None:
    from research.typeanywhere_v1.dataset import _augment_world_3d, apply_keystone_warp

    rng = np.random.default_rng(7)
    world = np.zeros((40, 2, 21, 3), dtype=np.float32)
    world[:, 0, :, 0] = -0.10
    world[:, 1, :, 0] = 0.10
    world[:, :, [4, 8, 12, 16, 20], 2] = rng.uniform(0.0, 0.04, size=(40, 2, 5)).astype(np.float32)
    aug = _augment_world_3d(world, rng, desk_v23=True)
    assert aug.shape == world.shape
    assert np.all(np.isfinite(aug))

    lm, _ = _synthetic_hand_sequence(num_frames=16)
    warped = apply_keystone_warp(lm, rng, strength=0.12)
    assert warped.shape == lm.shape
    assert np.all(np.isfinite(warped))


def test_causal_60hz_timestamp_resampler() -> None:
    from research.typeanywhere_v1.evaluate import _subsample_stream_for_fps
    from research.typeanywhere_v1.motion_model import CausalMotionConformer
    from research.typeanywhere_v1.pipeline import GhostTypeNeuralDecoder
    from research.typeanywhere_v1.word_lattice_decoder import (
        LatticeConfig,
        WordLatticeLMDecoder,
        build_english_lexicon,
    )

    lm_60, pres_60 = _synthetic_hand_sequence(num_frames=60)
    lex = build_english_lexicon(15_000)
    lat = WordLatticeLMDecoder(
        cfg=LatticeConfig(lexicon_size=15_000, enable_drift=False, enable_ctc_rescore=False),
        lexicon=lex,
        load_lm=False,
    )
    model = CausalMotionConformer(
        input_dim=665,
        d_model=28,
        n_heads=4,
        n_layers=1,
        conv_kernel=5,
        attn_window=16,
    )
    dec = GhostTypeNeuralDecoder(motion_model=model, bert_model=lat, device="cpu")

    # 60 FPS baseline ticks
    for i in range(60):
        dec.step(lm_60[i], pres_60[i], timestamp_s=i / 60.0)
    ticks_60 = dec._frame_idx
    assert ticks_60 == 60

    # 30 FPS subsampled stream resamples to ~60 ticks
    lm_30, pres_30, ts_30 = _subsample_stream_for_fps(lm_60, pres_60, src_fps=60.0, dst_fps=30.0)
    dec.reset_stream()
    for i in range(lm_30.shape[0]):
        dec.step(lm_30[i], pres_30[i], timestamp_s=float(ts_30[i]))
    assert abs(dec._frame_idx - ticks_60) <= 2

    # 24 FPS subsampled stream resamples to ~60 ticks
    lm_24, pres_24, ts_24 = _subsample_stream_for_fps(lm_60, pres_60, src_fps=60.0, dst_fps=24.0)
    dec.reset_stream()
    for i in range(lm_24.shape[0]):
        dec.step(lm_24[i], pres_24[i], timestamp_s=float(ts_24[i]))
    assert abs(dec._frame_idx - ticks_60) <= 3
