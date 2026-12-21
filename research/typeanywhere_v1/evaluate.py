"""Evaluation suite (CER, WER, Tap F1, Finger Acc) and local latency benchmark."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.sim_v1.keyboard import VOCAB_TOKENS
from research.typeanywhere_v1.contextual_decoder import (
    MotionBertForTyping,
    build_prefix_ids,
)
from research.typeanywhere_v1.dataset import (
    KEY_IDX_TO_TOKEN,
    PRINTABLE_TOKENS,
    TOKEN_TO_PRINTABLE_IDX,
)
from research.typeanywhere_v1.features import PER_HAND_DIM, extract_motion_features
from research.typeanywhere_v1.motion_model import CausalMotionConformer, detect_per_finger_taps
from research.typeanywhere_v1.pipeline import (
    DEFAULT_MODEL_DIR,
    GhostTypeNeuralDecoder,
    key_logits_to_printable_probs,
    load_trained_models,
)
from research.typeanywhere_v1.word_lm_decoder import (
    MotionWordT5,
    build_event_descriptor,
    extract_event_kinematics,
)

# Home-row default key for Baseline 0 (heuristic palm-local tap + home-key rule)
_FINGER_HOME_CHAR: tuple[str, ...] = ("a", "s", "d", "f", " ", " ", "j", "k", "l", "a")


def levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(pred: str, ref: str) -> float:
    if not ref:
        return 0.0 if not pred else 1.0
    return levenshtein_distance(pred, ref) / len(ref)


def compute_wer(pred: str, ref: str) -> float:
    ref_words = ref.split()
    pred_words = pred.split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    return levenshtein_distance(pred_words, ref_words) / len(ref_words)


def greedy_ctc_decode(ctc_logits: np.ndarray) -> str:
    """Greedy CTC collapse over `(T, 35)` logits -> decoded text string."""
    ids = np.argmax(ctc_logits, axis=-1)
    chars: list[str] = []
    prev = -1
    for idx in ids:
        idx_i = int(idx)
        if idx_i != 0 and idx_i != prev:
            tok = KEY_IDX_TO_TOKEN[idx_i - 1]
            if tok == "backspace":
                if chars:
                    chars.pop()
            elif tok == "space":
                chars.append(" ")
            else:
                chars.append(tok)
        prev = idx_i
    return "".join(chars)


def detect_tap_peaks(
    probs: np.ndarray,
    *,
    threshold: float = 0.45,
    min_gap: int = 4,
) -> list[int]:
    """Detect local maxima above `threshold` with minimum frame separation."""
    peaks: list[int] = []
    last = -min_gap - 1
    for t in range(1, len(probs) - 1):
        p = float(probs[t])
        if (
            p >= threshold
            and p >= float(probs[t - 1])
            and p > float(probs[t + 1])
            and (t - last) >= min_gap
        ):
            peaks.append(t)
            last = t
    return peaks


def match_peaks_and_score(
    pred_peaks: list[int],
    gt_peaks: np.ndarray,
    pred_fingers: list[int] | None = None,
    gt_fingers: np.ndarray | None = None,
    *,
    tolerance: int = 3,
) -> tuple[int, int, int, int, int]:
    """Greedy one-to-one peak matching -> (tp, fp, fn, finger_correct, finger_total)."""
    used_gt: set[int] = set()
    tp = 0
    finger_correct = 0
    for pi, p in enumerate(pred_peaks):
        best_gi = -1
        best_dist = tolerance + 1
        for gi, g in enumerate(gt_peaks):
            if gi in used_gt:
                continue
            d = abs(int(p) - int(g))
            if d <= tolerance and d < best_dist:
                best_dist = d
                best_gi = gi
        if best_gi >= 0:
            used_gt.add(best_gi)
            tp += 1
            if (
                pred_fingers is not None
                and gt_fingers is not None
                and pred_fingers[pi] == int(gt_fingers[best_gi])
            ):
                finger_correct += 1
    fp = len(pred_peaks) - tp
    fn = len(gt_peaks) - tp
    return tp, fp, fn, finger_correct, tp


def heuristic_baseline_decode(features: np.ndarray) -> tuple[list[int], list[int], str]:
    """Baseline 0: simple fingertip downward-velocity peak + home-key mapping."""
    # Tip landmark indices inside hand: 4, 8, 12, 16, 20
    tip_ids = (4, 8, 12, 16, 20)
    # In per-hand feature layout (228 floats), vel starts at offset 63, shape (21, 3)
    # z-axis is palm dorsal normal; downward strike has negative v_z.
    scores = np.zeros(features.shape[0], dtype=np.float32)
    best_finger = np.zeros(features.shape[0], dtype=np.int32)
    for t in range(features.shape[0]):
        best_val = 0.0
        bf = 3
        for h in range(2):
            off = h * PER_HAND_DIM + 63
            for d_i, j in enumerate(tip_ids):
                vz = float(features[t, off + j * 3 + 2])
                if vz > best_val:
                    best_val = vz
                    bf = (4 - d_i) if h == 0 else (5 + d_i)
        scores[t] = best_val
        best_finger[t] = bf
    # Adaptive threshold relative to 92nd percentile of unit-scaled velocity
    thr = max(0.35, float(np.percentile(scores, 92)) * 0.65)
    peaks = detect_tap_peaks(scores, threshold=thr, min_gap=6)
    fingers = [int(best_finger[p]) for p in peaks]
    text = "".join(_FINGER_HOME_CHAR[f] for f in fingers)
    return peaks, fingers, text


@torch.no_grad()
def evaluate_split(
    data_dir: Path | str,
    split: str,
    motion_model: CausalMotionConformer,
    bert_model: MotionBertForTyping,
    tokenizer: Any | None,
    *,
    device: torch.device | str = "cpu",
    tap_threshold: float = 0.50,
    prior_alpha: float = 0.20,
    min_gap: int = 5,
) -> dict[str, Any]:
    """Evaluate Baseline 0, Model A, Model B, and Model C on a split."""
    ddir = Path(data_dir)
    dev = torch.device(device)
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["splits"][split]

    motion_model.to(dev).eval()
    bert_model.to(dev).eval()

    model_names = ("baseline_0", "model_a_ctc", "model_b_typeanywhere", "model_c_ghosttype")
    agg: dict[str, dict[str, Any]] = {
        m: {
            "cer_sum": 0.0,
            "wer_sum": 0.0,
            "n": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "f_ok": 0,
            "f_tot": 0,
            "by_style": defaultdict(lambda: {"cer_sum": 0.0, "wer_sum": 0.0, "n": 0}),
            "by_elev": defaultdict(lambda: {"cer_sum": 0.0, "wer_sum": 0.0, "n": 0}),
        }
        for m in model_names
    }

    empty_prefix = build_prefix_ids(
        tokenizer,
        "",
        cls_token_id=bert_model.cls_token_id,
        sep_token_id=bert_model.sep_token_id,
    )

    for rec in records:
        ref = rec["text"].lower()
        style = rec["style_bucket"]
        elev = rec["elevation_bucket"]
        with np.load(ddir / rec["path"], allow_pickle=False) as d:
            landmarks = d["landmarks"]
            hand_present = d["hand_present"]
            gt_peaks = d["frame_peak"]
            gt_fingers = d["finger_id"]

        feats = extract_motion_features(landmarks, hand_present)

        # Baseline 0
        b_peaks, b_fingers, b_text = heuristic_baseline_decode(feats)
        tp, fp, fn, fok, ftot = match_peaks_and_score(b_peaks, gt_peaks, b_fingers, gt_fingers)
        _record_metric(agg["baseline_0"], b_text, ref, style, elev, tp, fp, fn, fok, ftot)

        # Stage 1 forward
        x = torch.from_numpy(feats).unsqueeze(0).to(dev)
        out = motion_model(x)
        ctc_np = out["ctc_logits"][0].float().cpu().numpy()
        tap_prob = torch.sigmoid(out["tap_logits"][0]).float().cpu().numpy()
        finger_probs = F.softmax(out["finger_logits"][0].float(), dim=-1).cpu().numpy()
        key_logits = out["key_logits"][0].float().cpu().numpy()

        peaks = detect_tap_peaks(tap_prob, threshold=tap_threshold, min_gap=min_gap)
        pred_fingers = [int(np.argmax(finger_probs[p])) for p in peaks]
        tp, fp, fn, fok, ftot = match_peaks_and_score(peaks, gt_peaks, pred_fingers, gt_fingers)

        # Model A: Motion-only greedy CTC
        ctc_text = greedy_ctc_decode(ctc_np)
        _record_metric(agg["model_a_ctc"], ctc_text, ref, style, elev, tp, fp, fn, fok, ftot)

        if peaks:
            fp_seq = np.stack([finger_probs[p] for p in peaks], axis=0)
            kp_seq = np.stack([key_logits_to_printable_probs(key_logits[p]) for p in peaks], axis=0)

            # Model B: Pure TypeAnywhere (uniform key prior)
            cands_b = bert_model.decode_candidates(
                empty_prefix,
                fp_seq,
                None,
                top_k=1,
                use_key_prior=False,
                device=dev,
            )
            text_b = cands_b[0] if cands_b else ""

            # Model C: Full GhostType (motion-fused)
            cands_c = bert_model.decode_candidates(
                empty_prefix,
                fp_seq,
                kp_seq,
                top_k=1,
                use_key_prior=True,
                prior_alpha=prior_alpha,
                device=dev,
            )
            text_c = cands_c[0] if cands_c else ""
        else:
            text_b = ""
            text_c = ""

        _record_metric(agg["model_b_typeanywhere"], text_b, ref, style, elev, tp, fp, fn, fok, ftot)
        _record_metric(agg["model_c_ghosttype"], text_c, ref, style, elev, tp, fp, fn, fok, ftot)

    summary: dict[str, Any] = {"split": split, "num_episodes": len(records), "models": {}}
    for m in model_names:
        a = agg[m]
        n = max(a["n"], 1)
        prec = a["tp"] / max(a["tp"] + a["fp"], 1)
        rec_s = a["tp"] / max(a["tp"] + a["fn"], 1)
        f1 = 2 * prec * rec_s / max(prec + rec_s, 1e-8)
        summary["models"][m] = {
            "cer": round(a["cer_sum"] / n, 4),
            "wer": round(a["wer_sum"] / n, 4),
            "tap_precision": round(prec, 4),
            "tap_recall": round(rec_s, 4),
            "tap_f1": round(f1, 4),
            "finger_acc": round(a["f_ok"] / max(a["f_tot"], 1), 4),
            "by_style": {
                k: {
                    "cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                    "wer": round(v["wer_sum"] / max(v["n"], 1), 4),
                    "n": v["n"],
                }
                for k, v in sorted(a["by_style"].items())
            },
            "by_elevation": {
                k: {
                    "cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                    "wer": round(v["wer_sum"] / max(v["n"], 1), 4),
                    "n": v["n"],
                }
                for k, v in sorted(a["by_elev"].items())
            },
        }
    return summary


def _record_metric(
    bucket: dict[str, Any],
    pred: str,
    ref: str,
    style: str,
    elev: str,
    tp: int,
    fp: int,
    fn: int,
    fok: int,
    ftot: int,
) -> None:
    cer = compute_cer(pred, ref)
    wer = compute_wer(pred, ref)
    bucket["cer_sum"] += cer
    bucket["wer_sum"] += wer
    bucket["n"] += 1
    bucket["tp"] += tp
    bucket["fp"] += fp
    bucket["fn"] += fn
    bucket["f_ok"] += fok
    bucket["f_tot"] += ftot
    bucket["by_style"][style]["cer_sum"] += cer
    bucket["by_style"][style]["wer_sum"] += wer
    bucket["by_style"][style]["n"] += 1
    bucket["by_elev"][elev]["cer_sum"] += cer
    bucket["by_elev"][elev]["wer_sum"] += wer
    bucket["by_elev"][elev]["n"] += 1


def extract_soft_events_from_outputs(
    feats: np.ndarray,
    ftap_probs: np.ndarray,
    fcls_probs: np.ndarray,
    key_logits: np.ndarray,
    *,
    event_threshold: float = 0.18,
    same_finger_min_gap: int = 4,
    key_gate: float = 1.0,
    key_temp: float = 1.0,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Detect per-finger soft motion events and pack `(M, 64)` descriptors."""
    events = detect_per_finger_taps(
        ftap_probs,
        fcls_probs,
        key_logits,
        threshold=event_threshold,
        same_finger_min_gap=same_finger_min_gap,
    )
    if not events:
        return [], np.zeros((0, 64), dtype=np.float32)

    descs: list[np.ndarray] = []
    prev_t = float(events[0]["t_sub"])
    for ev in events:
        dt_f = max(float(ev["t_sub"]) - prev_t, 0.0)
        prev_t = float(ev["t_sub"])
        kin = extract_event_kinematics(feats, ev["frame"], ev["finger_id"], dt_f)
        kp33 = key_logits_to_printable_probs(ev["key_logits"])
        desc = build_event_descriptor(
            ev["event_finger_probs"],
            ev["finger_tap_probs"],
            kp33,
            kin,
            key_gate=key_gate,
            key_temp=key_temp,
        )
        descs.append(desc)
    return events, np.stack(descs, axis=0)


@torch.no_grad()
def evaluate_v2_split(
    data_dir: Path | str,
    split: str,
    motion_model: CausalMotionConformer,
    word_lm: MotionWordT5,
    tokenizer: Any,
    *,
    device: torch.device | str = "cpu",
    event_threshold: float = 0.18,
    tap_eval_threshold: float = 0.30,
    same_finger_min_gap: int = 4,
    key_temp: float = 1.0,
    lambda_ctc: float = 0.25,
    num_beams: int = 4,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Evaluate Baseline 0, Model A/B/C/D (v2) on a locked donor-disjoint split."""
    ddir = Path(data_dir)
    dev = torch.device(device)
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["splits"][split]
    if max_episodes is not None:
        records = records[:max_episodes]

    motion_model.to(dev).eval()
    word_lm.to(dev).eval()

    model_names = (
        "baseline_0",
        "model_a_ctc_v2",
        "model_b_word_t5_pure",
        "model_c_word_t5_fused",
        "model_d_ghosttype_v2",
    )
    agg: dict[str, dict[str, Any]] = {
        m: {
            "cer_sum": 0.0,
            "wer_sum": 0.0,
            "n": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "f_ok": 0,
            "f_tot": 0,
            "by_style": defaultdict(lambda: {"cer_sum": 0.0, "wer_sum": 0.0, "n": 0}),
            "by_elev": defaultdict(lambda: {"cer_sum": 0.0, "wer_sum": 0.0, "n": 0}),
        }
        for m in model_names
    }

    for rec in records:
        ref = rec["text"].lower()
        style = rec["style_bucket"]
        elev = rec["elevation_bucket"]
        with np.load(ddir / rec["path"], allow_pickle=False) as d:
            landmarks = d["landmarks"]
            hand_present = d["hand_present"]
            gt_peaks = d["frame_peak"]
            gt_fingers = d["finger_id"]

        feats = extract_motion_features(landmarks, hand_present)

        # Baseline 0
        b_peaks, b_fingers, b_text = heuristic_baseline_decode(feats)
        tp0, fp0, fn0, fok0, ftot0 = match_peaks_and_score(b_peaks, gt_peaks, b_fingers, gt_fingers)
        _record_metric(agg["baseline_0"], b_text, ref, style, elev, tp0, fp0, fn0, fok0, ftot0)

        # Stage 1 v2 forward
        x = torch.from_numpy(feats).unsqueeze(0).to(dev)
        out = motion_model(x)
        ctc_logits = out["ctc_logits"][0].float()
        ctc_lp = F.log_softmax(ctc_logits, dim=-1)
        ctc_np = ctc_logits.cpu().numpy()
        ftap_probs = torch.sigmoid(out["finger_tap_logits"][0]).float().cpu().numpy()
        fcls_probs = F.softmax(out["finger_logits"][0].float(), dim=-1).cpu().numpy()
        key_logits = out["key_logits"][0].float().cpu().numpy()

        # Per-finger tap metrics (zero cross-finger suppression)
        tap_events = detect_per_finger_taps(
            ftap_probs,
            fcls_probs,
            key_logits,
            threshold=tap_eval_threshold,
            same_finger_min_gap=same_finger_min_gap,
        )
        pred_peaks = [int(e["frame"]) for e in tap_events]
        pred_fingers = [int(e["finger_id"]) for e in tap_events]
        tp, fp, fn, fok, ftot = match_peaks_and_score(
            pred_peaks, gt_peaks, pred_fingers, gt_fingers
        )

        # Model A (v2): greedy CTC
        ctc_text = greedy_ctc_decode(ctc_np)
        _record_metric(agg["model_a_ctc_v2"], ctc_text, ref, style, elev, tp, fp, fn, fok, ftot)

        # Soft high-recall events for Word-Level T5
        _, desc_pure = extract_soft_events_from_outputs(
            feats,
            ftap_probs,
            fcls_probs,
            key_logits,
            event_threshold=event_threshold,
            same_finger_min_gap=same_finger_min_gap,
            key_gate=0.0,
            key_temp=key_temp,
        )
        _, desc_fused = extract_soft_events_from_outputs(
            feats,
            ftap_probs,
            fcls_probs,
            key_logits,
            event_threshold=event_threshold,
            same_finger_min_gap=same_finger_min_gap,
            key_gate=1.0,
            key_temp=key_temp,
        )

        if desc_fused.shape[0] > 0:
            cands_b = word_lm.decode_word_candidates(
                tokenizer,
                "",
                desc_pure,
                ctc_log_probs=None,
                num_beams=num_beams,
                top_k=1,
                lambda_ctc=0.0,
                device=dev,
            )
            text_b = cands_b[0] if cands_b else ""

            cands_c = word_lm.decode_word_candidates(
                tokenizer,
                "",
                desc_fused,
                ctc_log_probs=None,
                num_beams=num_beams,
                top_k=1,
                lambda_ctc=0.0,
                device=dev,
            )
            text_c = cands_c[0] if cands_c else ""

            cands_d = word_lm.decode_word_candidates(
                tokenizer,
                "",
                desc_fused,
                ctc_log_probs=ctc_lp,
                num_beams=num_beams,
                top_k=1,
                lambda_ctc=lambda_ctc,
                device=dev,
            )
            text_d = cands_d[0] if cands_d else ""
        else:
            text_b = text_c = text_d = ""

        _record_metric(agg["model_b_word_t5_pure"], text_b, ref, style, elev, tp, fp, fn, fok, ftot)
        _record_metric(
            agg["model_c_word_t5_fused"], text_c, ref, style, elev, tp, fp, fn, fok, ftot
        )
        _record_metric(agg["model_d_ghosttype_v2"], text_d, ref, style, elev, tp, fp, fn, fok, ftot)

    summary: dict[str, Any] = {"split": split, "num_episodes": len(records), "models": {}}
    for m in model_names:
        a = agg[m]
        n = max(a["n"], 1)
        prec = a["tp"] / max(a["tp"] + a["fp"], 1)
        rec_s = a["tp"] / max(a["tp"] + a["fn"], 1)
        f1 = 2.0 * prec * rec_s / max(prec + rec_s, 1e-8)
        summary["models"][m] = {
            "cer": round(a["cer_sum"] / n, 4),
            "wer": round(a["wer_sum"] / n, 4),
            "tap_precision": round(prec, 4),
            "tap_recall": round(rec_s, 4),
            "tap_f1": round(f1, 4),
            "finger_acc": round(a["f_ok"] / max(a["f_tot"], 1), 4),
            "by_style": {
                k: {
                    "cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                    "wer": round(v["wer_sum"] / max(v["n"], 1), 4),
                    "n": v["n"],
                }
                for k, v in sorted(a["by_style"].items())
            },
            "by_elevation": {
                k: {
                    "cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                    "wer": round(v["wer_sum"] / max(v["n"], 1), 4),
                    "n": v["n"],
                }
                for k, v in sorted(a["by_elev"].items())
            },
        }
    return summary


def _hwt_240_to_60_phrase(
    world_all: np.ndarray,
    valid_all: np.ndarray,
    frames_arr: np.ndarray,
    fingers_arr: np.ndarray,
    idxs: list[int],
    pad_240: int = 48,
) -> dict[str, Any] | None:
    """Slice 240 Hz HWT capture, find bottom-of-stroke Z peaks, and decimate `[::4]` to 60 Hz."""
    from research.typing_motion.synthesis import TIPS

    f_start = max(0, int(frames_arr[idxs[0]]) - pad_240)
    f_end = min(int(world_all.shape[0]), int(frames_arr[idxs[-1]]) + pad_240)
    if f_end - f_start < 40:
        return None
    w_240 = world_all[f_start:f_end].astype(np.float32)
    if not np.all(np.isfinite(w_240)):
        return None
    v_240 = valid_all[f_start:f_end]

    # Match research/typing_motion/synthesis.py:46-48 bottom-of-stroke Z peak search
    gt_peaks_60: list[int] = []
    gt_fingers: list[int] = []
    for i in idxs:
        f240 = int(frames_arr[i]) - f_start
        fid = int(fingers_arr[i])
        hand = fid // 5
        tip_idx = int(TIPS[4 - fid if hand == 0 else fid - 5])
        w_lo = max(0, f240 - 12)
        w_hi = min(w_240.shape[0], f240 + 6)
        if w_hi <= w_lo:
            peak_240 = f240
        else:
            z_win = w_240[w_lo:w_hi, hand, tip_idx, 2]
            peak_240 = w_lo + int(np.argmin(z_win))
        gt_peaks_60.append(round(peak_240 / 4.0))
        gt_fingers.append(fid)

    world_60 = w_240[::4]
    valid_60 = v_240[::4].all(axis=-1)
    if world_60.shape[0] < 10:
        return None
    return {
        "world": world_60,
        "present": valid_60,
        "gt_peaks": np.array(gt_peaks_60, dtype=np.int32),
        "gt_fingers": np.array(gt_fingers, dtype=np.int32),
    }


@torch.no_grad()
def evaluate_real_hwt_phrases(
    donor: str,
    motion_model: CausalMotionConformer,
    word_lm: MotionWordT5 | None,
    tokenizer: Any | None,
    *,
    lattice_decoder: Any | None = None,
    device: torch.device | str = "cpu",
    elevation_deg: float = 72.0,
    max_phrases: int = 25,
    event_threshold: float = 0.18,
    lattice_event_threshold: float = 0.25,
    tap_eval_threshold: float = 0.30,
    same_finger_min_gap: int = 4,
    key_temp: float = 1.0,
    lambda_ctc: float = 0.25,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Evaluate real unsynthesized continuous `How We Type` phrases at 60 Hz (`[::4]`), 72°."""
    from research.sim_v1.noise import CameraNoiseConfig, observe

    dev = torch.device(device)
    motion_model.to(dev).eval()
    if word_lm is not None:
        word_lm.to(dev).eval()

    npz_candidates = (
        Path("outputs/reference") / f"{donor}.npz",
        Path("/app/outputs/reference") / f"{donor}.npz",
        Path("/vol/reference") / f"{donor}.npz",
    )
    npz_path = next((p for p in npz_candidates if p.exists()), None)
    if npz_path is None:
        return {"donor": donor, "num_phrases": 0, "examples": []}

    with np.load(npz_path, allow_pickle=False) as d:
        world_all = d["world"]  # (T, 2, 21, 3)
        valid_all = d["valid"]  # (T, 2, 21)
        frames_arr = d["frame"]  # (N,)
        tokens_arr = d["token"]  # (N,)
        fingers_arr = d["finger"]  # (N,)
        phrase_arr = d["phrase"]  # (N,)

    # Group real continuous human phrases (15..50 chars, no backspace, finite world frames)
    by_pid: dict[int, list[int]] = defaultdict(list)
    for idx, pid in enumerate(phrase_arr):
        by_pid[int(pid)].append(idx)

    phrases: list[dict[str, Any]] = []
    for pid in sorted(by_pid.keys()):
        idxs = sorted(by_pid[pid], key=lambda i: int(frames_arr[i]))
        toks = [str(tokens_arr[i]).lower() for i in idxs]
        if any(t in ("backspace", "bksp", "delete", "enter", "return") for t in toks):
            continue
        chars: list[str] = []
        valid_phrase = True
        for t in toks:
            if t == "space":
                chars.append(" ")
            elif len(t) == 1:
                chars.append(t)
            else:
                valid_phrase = False
                break
        if not valid_phrase or not (15 <= len(chars) <= 50):
            continue
        ph_60 = _hwt_240_to_60_phrase(
            world_all, valid_all, frames_arr, fingers_arr, idxs, pad_240=48
        )
        if ph_60 is None:
            continue
        ph_60["text"] = "".join(chars)
        phrases.append(ph_60)
        if len(phrases) >= max_phrases:
            break

    rng = np.random.default_rng(20261221 + int(donor))
    cfg = CameraNoiseConfig(
        elevation_deg=elevation_deg,
        azimuth_deg=0.0,
        camera_distance=0.52,
        sigma_xy=0.0015,
        sigma_z=0.0045,
        frame_dropout_prob=0.0,
        landmark_dropout_prob=0.0,
        handedness_flicker_prob=0.0,
        skip_prob=0.0,
    )

    a_cer = a_wer = d_cer = d_wer = e_cer = e_wer = f_cer = f_wer = 0.0
    fok = ftot = tp = fp = fn = 0
    examples: list[dict[str, Any]] = []

    for ph in phrases:
        world = ph["world"]
        base_present = ph.get("present", np.ones((world.shape[0], 2), dtype=bool))
        lm, pres, _, _ = observe(world, base_present, rng, cfg)
        inc_desk = int(getattr(motion_model, "input_dim", 665)) >= 665
        feats = extract_motion_features(lm, pres, include_desk_splay=inc_desk)
        x = torch.from_numpy(feats).unsqueeze(0).to(dev)
        out = motion_model(x)
        ctc_logits = out["ctc_logits"][0].float()
        ctc_lp = F.log_softmax(ctc_logits, dim=-1)
        pred_a = greedy_ctc_decode(ctc_logits.cpu().numpy())
        ftap_p = torch.sigmoid(out["finger_tap_logits"][0]).float().cpu().numpy()
        fcls_p = F.softmax(out["finger_logits"][0].float(), dim=-1).cpu().numpy()
        key_l = out["key_logits"][0].float().cpu().numpy()

        evs = detect_per_finger_taps(
            ftap_p,
            fcls_p,
            key_l,
            threshold=tap_eval_threshold,
            same_finger_min_gap=same_finger_min_gap,
        )
        t_i, fp_i, fn_i, ok_i, tot_i = match_peaks_and_score(
            [e["frame"] for e in evs],
            ph["gt_peaks"],
            [e["finger_id"] for e in evs],
            ph["gt_fingers"],
        )
        tp += t_i
        fp += fp_i
        fn += fn_i
        fok += ok_i
        ftot += tot_i

        _, descs = extract_soft_events_from_outputs(
            feats,
            ftap_p,
            fcls_p,
            key_l,
            event_threshold=event_threshold,
            same_finger_min_gap=same_finger_min_gap,
            key_gate=1.0,
            key_temp=key_temp,
        )
        if word_lm is not None and tokenizer is not None and descs.shape[0] > 0:
            cands_d = word_lm.decode_word_candidates(
                tokenizer,
                "",
                descs,
                ctc_log_probs=ctc_lp,
                num_beams=4,
                top_k=1,
                lambda_ctc=lambda_ctc,
                device=dev,
            )
            pred_d = cands_d[0] if cands_d else ""
        else:
            pred_d = ""

        pred_e = pred_f = ""
        drift_info: dict[str, Any] = {}
        if lattice_decoder is not None:
            lat_evs = detect_per_finger_taps(
                ftap_p,
                fcls_p,
                key_l,
                threshold=lattice_event_threshold,
                same_finger_min_gap=same_finger_min_gap,
            )
            if lat_evs:
                kp33 = np.stack(
                    [key_logits_to_printable_probs(e["key_logits"]) for e in lat_evs],
                    axis=0,
                )
                efp = np.stack([e["event_finger_probs"] for e in lat_evs], axis=0)
                tp_arr = np.array([float(e["tap_prob"]) for e in lat_evs], dtype=np.float32)
                t_sub = np.array([float(e["t_sub"]) for e in lat_evs], dtype=np.float32)
                dt_arr = np.empty_like(t_sub)
                dt_arr[0] = 12.0
                if len(t_sub) > 1:
                    dt_arr[1:] = np.maximum(t_sub[1:] - t_sub[:-1], 0.5)
                res_e = lattice_decoder.decode(
                    kp33,
                    efp,
                    tp_arr,
                    dt_arr,
                    ctc_log_probs=ctc_lp,
                    enable_drift=False,
                    top_k=1,
                )
                res_f = lattice_decoder.decode(
                    kp33,
                    efp,
                    tp_arr,
                    dt_arr,
                    ctc_log_probs=ctc_lp,
                    enable_drift=True,
                    top_k=1,
                )
                pred_e = res_e["text"]
                pred_f = res_f["text"]
                drift_info = {
                    "delta_l": res_f["delta_l"],
                    "delta_r": res_f["delta_r"],
                    "w_strict": res_f["w_strict"],
                }

        ref = ph["text"].lower()
        a_cer += compute_cer(pred_a, ref)
        a_wer += compute_wer(pred_a, ref)
        d_cer += compute_cer(pred_d, ref)
        d_wer += compute_wer(pred_d, ref)
        e_cer += compute_cer(pred_e, ref)
        e_wer += compute_wer(pred_e, ref)
        f_cer += compute_cer(pred_f, ref)
        f_wer += compute_wer(pred_f, ref)
        if len(examples) < max_examples:
            ex: dict[str, Any] = {"gt": ref, "model_a": pred_a, "model_d": pred_d}
            if lattice_decoder is not None:
                ex["model_e"] = pred_e
                ex["model_f"] = pred_f
                ex.update(drift_info)
            examples.append(ex)

    n = max(len(phrases), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
    out_d: dict[str, Any] = {
        "donor": donor,
        "elevation_deg": elevation_deg,
        "fps": 60,
        "num_phrases": len(phrases),
        "model_a_cer": round(a_cer / n, 4),
        "model_a_wer": round(a_wer / n, 4),
        "model_d_cer": round(d_cer / n, 4),
        "model_d_wer": round(d_wer / n, 4),
        "tap_precision": round(prec, 4),
        "tap_recall": round(rec, 4),
        "tap_f1": round(f1, 4),
        "finger_acc": round(fok / max(ftot, 1), 4),
        "examples": examples,
    }
    if lattice_decoder is not None:
        out_d["model_e_cer"] = round(e_cer / n, 4)
        out_d["model_e_wer"] = round(e_wer / n, 4)
        out_d["model_f_cer"] = round(f_cer / n, 4)
        out_d["model_f_wer"] = round(f_wer / n, 4)
    return out_d


def apply_desk_view_splay_world(
    world: np.ndarray,
    *,
    left_yaw_deg: float = 28.0,
    right_yaw_deg: float = -30.0,
    narrow_spacing_m: float = 0.045,
) -> np.ndarray:
    """Apply fixed ergonomic V-splay yaw and narrow inter-hand spacing to 3D world coords."""
    out = world.astype(np.float32).copy()
    n_hands = min(2, out.shape[1])
    for h, yaw_deg in enumerate((left_yaw_deg, right_yaw_deg)[:n_hands]):
        rz = math.radians(float(yaw_deg))
        cz, sz = math.cos(rz), math.sin(rz)
        rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        pivot = np.nanmedian(out[:, h, [0, 5, 9, 13, 17], :].mean(axis=1), axis=0)
        pivot = np.where(np.isfinite(pivot), pivot, out[0, h, 0, :])
        dx = (0.5 * narrow_spacing_m) if h == 0 else (-0.5 * narrow_spacing_m)
        shift = np.array([dx, 0.0, 0.0], dtype=np.float32)
        out[:, h, :, :] = (
            (out[:, h, :, :] - pivot[None, None, :]) @ rot_z.T
            + pivot[None, None, :]
            + shift[None, None, :]
        )
    return out


def _subsample_stream_for_fps(
    landmarks: np.ndarray,
    present: np.ndarray,
    *,
    src_fps: float = 60.0,
    dst_fps: float = 28.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample a 60 Hz sequence to `dst_fps` via linear interpolation with timestamps."""
    t_len = int(landmarks.shape[0])
    if t_len == 0:
        return landmarks, present, np.zeros(0, dtype=np.float64)
    duration = (t_len - 1) / src_fps
    n_dst = max(2, int(math.floor(duration * dst_fps)) + 1)
    ts = np.arange(n_dst, dtype=np.float64) / dst_fps
    src_pos = np.clip(ts * src_fps, 0.0, float(t_len - 1))
    out_lm = np.zeros((n_dst, 2, 21, 3), dtype=np.float32)
    out_pr = np.zeros((n_dst, 2), dtype=bool)
    for i, sp in enumerate(src_pos):
        i0 = int(math.floor(sp))
        i1 = min(i0 + 1, t_len - 1)
        alpha = float(sp - i0)
        for h in range(2):
            p0 = bool(present[i0, h])
            p1 = bool(present[i1, h])
            if p0 and p1:
                out_lm[i, h] = (1.0 - alpha) * landmarks[i0, h] + alpha * landmarks[i1, h]
                out_pr[i, h] = True
            elif p0 and alpha < 0.5:
                out_lm[i, h] = landmarks[i0, h]
                out_pr[i, h] = True
            elif p1 and alpha >= 0.5:
                out_lm[i, h] = landmarks[i1, h]
                out_pr[i, h] = True
    return out_lm, out_pr, ts


@torch.no_grad()
def evaluate_angled_desk_view_stress(
    motion_model: CausalMotionConformer,
    lattice_decoder: Any,
    *,
    data_dir: Path | str | None = None,
    donor: str = "173269",
    device: torch.device | str = "cpu",
    max_synth_episodes: int = 80,
    max_real_phrases: int = 25,
    left_yaw_deg: float = 28.0,
    right_yaw_deg: float = -30.0,
    narrow_spacing_m: float = 0.045,
    elevation_deg: float = 88.0,
    z_scale: float = -0.25,
    camera_fps: float = 28.0,
    event_threshold: float = 0.35,
    same_finger_min_gap: int = 4,
    use_resampler: bool = True,
) -> dict[str, Any]:
    """Stress-test angled overhead Desk View (+28°/-30° V-splay, -4.5cm, 88°, z=-0.25, 28 FPS)."""
    from research.sim_v1.noise import CameraNoiseConfig, observe

    dev = torch.device(device)
    motion_model.to(dev).eval()
    cfg = CameraNoiseConfig(
        elevation_deg=elevation_deg,
        azimuth_deg=0.0,
        camera_distance=0.52,
        sigma_xy=0.0018,
        sigma_z=0.0065,
        frame_dropout_prob=0.0,
        landmark_dropout_prob=0.0,
        handedness_flicker_prob=0.0,
        skip_prob=0.0,
    )
    include_desk = int(getattr(motion_model, "input_dim", 665)) >= 665
    decoder = GhostTypeNeuralDecoder(
        motion_model=motion_model,
        bert_model=lattice_decoder,
        device=dev,
        event_threshold=event_threshold,
        tap_threshold=event_threshold,
        min_tap_gap_frames=same_finger_min_gap,
        max_compose_taps=64,
        max_editable_words=64,
        auto_redecode=False,
    )

    def _run_world_items(items: list[dict[str, Any]], seed_base: int) -> dict[str, Any]:
        rng = np.random.default_rng(seed_base)
        tp = fp = fn = fok = ftot = 0
        cer_sum = wer_sum = 0.0
        for item in items:
            world_s = apply_desk_view_splay_world(
                item["world"],
                left_yaw_deg=left_yaw_deg,
                right_yaw_deg=right_yaw_deg,
                narrow_spacing_m=narrow_spacing_m,
            )
            base_pr = item.get("present", np.ones((world_s.shape[0], 2), dtype=bool))
            lm, pres, _, _ = observe(world_s, base_pr, rng, cfg)
            lm = lm.copy()
            lm[..., 2] = lm[..., 2] * float(z_scale)
            lm_fps, pr_fps, ts_fps = _subsample_stream_for_fps(
                lm, pres, src_fps=60.0, dst_fps=camera_fps
            )

            decoder.reset_stream()
            decoder.clear_all()
            if use_resampler:
                for i in range(lm_fps.shape[0]):
                    decoder.step(lm_fps[i], pr_fps[i], timestamp_s=float(ts_fps[i]))
            else:
                for i in range(lm_fps.shape[0]):
                    decoder.step(lm_fps[i], pr_fps[i], timestamp_s=None)

            if decoder.tap_buffer:
                decoder._redecode_compose()
            pred_text = (decoder.committed_text + " " + decoder.compose_text).strip()
            ref_text = item["text"].strip().lower()
            cer_sum += compute_cer(pred_text, ref_text)
            wer_sum += compute_wer(pred_text, ref_text)

            # Tap/finger scoring on resampled 60 Hz stream for apples-to-apples GT peak matching
            feats = extract_motion_features(lm, pres, include_desk_splay=include_desk)
            x = torch.from_numpy(feats).unsqueeze(0).to(dev)
            out = motion_model(x)
            ftap_p = torch.sigmoid(out["finger_tap_logits"][0]).float().cpu().numpy()
            fcls_p = F.softmax(out["finger_logits"][0].float(), dim=-1).cpu().numpy()
            key_l = out["key_logits"][0].float().cpu().numpy()
            evs = detect_per_finger_taps(
                ftap_p,
                fcls_p,
                key_l,
                threshold=event_threshold,
                same_finger_min_gap=same_finger_min_gap,
            )
            t_i, fp_i, fn_i, ok_i, tot_i = match_peaks_and_score(
                [e["frame"] for e in evs],
                item["gt_peaks"],
                [e["finger_id"] for e in evs],
                item["gt_fingers"],
            )
            tp += t_i
            fp += fp_i
            fn += fn_i
            fok += ok_i
            ftot += tot_i

        n = max(len(items), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        return {
            "num_items": len(items),
            "tap_precision": round(prec, 4),
            "tap_recall": round(rec, 4),
            "tap_f1": round(f1, 4),
            "finger_acc": round(fok / max(ftot, 1), 4),
            "cer": round(cer_sum / n, 4),
            "wer": round(wer_sum / n, 4),
        }

    result: dict[str, Any] = {
        "config": {
            "left_yaw_deg": left_yaw_deg,
            "right_yaw_deg": right_yaw_deg,
            "narrow_spacing_m": narrow_spacing_m,
            "elevation_deg": elevation_deg,
            "z_scale": z_scale,
            "camera_fps": camera_fps,
            "event_threshold": event_threshold,
            "use_resampler": use_resampler,
            "input_dim": int(getattr(motion_model, "input_dim", 665)),
        }
    }

    if data_dir is not None:
        ddir = Path(data_dir)
        manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))
        recs = manifest["splits"]["test"][:max_synth_episodes]
        synth_items: list[dict[str, Any]] = []
        for rec in recs:
            with np.load(ddir / rec["path"], allow_pickle=False) as d:
                synth_items.append(
                    {
                        "world": d["world_xyz_m"],
                        "present": d["hand_present"],
                        "gt_peaks": [int(p) for p in d["frame_peak"]],
                        "gt_fingers": [int(f) for f in d["finger_id"]],
                        "text": rec["text"],
                    }
                )
        result["blind_test_stress"] = _run_world_items(synth_items, seed_base=991001)

    npz_candidates = (
        Path("outputs/reference") / f"{donor}.npz",
        Path("/app/outputs/reference") / f"{donor}.npz",
        Path("/vol/reference") / f"{donor}.npz",
    )
    npz_path = next((p for p in npz_candidates if p.exists()), None)
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as d:
            world_all = d["world"]
            valid_all = d["valid"]
            frames_arr = d["frame"]
            tokens_arr = d["token"]
            fingers_arr = d["finger"]
            phrase_arr = d["phrase"]
        by_pid: dict[int, list[int]] = defaultdict(list)
        for idx, pid in enumerate(phrase_arr):
            by_pid[int(pid)].append(idx)
        real_items: list[dict[str, Any]] = []
        for pid in sorted(by_pid.keys()):
            idxs = sorted(by_pid[pid], key=lambda i: int(frames_arr[i]))
            toks = [str(tokens_arr[i]).lower() for i in idxs]
            if any(t in ("backspace", "bksp", "delete", "enter", "return") for t in toks):
                continue
            chars: list[str] = []
            ok = True
            for t in toks:
                if t == "space":
                    chars.append(" ")
                elif len(t) == 1:
                    chars.append(t)
                else:
                    ok = False
                    break
            if not ok or not (15 <= len(chars) <= 50):
                continue
            ph_60 = _hwt_240_to_60_phrase(
                world_all, valid_all, frames_arr, fingers_arr, idxs, pad_240=48
            )
            if ph_60 is None:
                continue
            ph_60["text"] = "".join(chars)
            real_items.append(ph_60)
            if len(real_items) >= max_real_phrases:
                break
        result["real_hwt_stress"] = _run_world_items(real_items, seed_base=992002)

    return result


def benchmark_local_latency(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    *,
    num_frames: int = 300,
    warmup: int = 20,
    device: str = "auto",
) -> dict[str, Any]:
    """Measure streaming per-frame `step()` latency split by non-tap vs tap-decode."""
    decoder = GhostTypeNeuralDecoder.from_checkpoint_dir(model_dir, device=device)
    rng = np.random.default_rng(1234)
    landmarks = rng.uniform(0.25, 0.75, size=(num_frames, 2, 21, 3)).astype(np.float32)
    landmarks[..., 2] = rng.normal(0.0, 0.02, size=(num_frames, 2, 21)).astype(np.float32)
    present = np.ones((num_frames, 2), dtype=bool)

    for i in range(warmup):
        decoder.step(landmarks[i % num_frames], present[i % num_frames])

    decoder.reset_stream()
    decoder.clear_all()
    all_ms: list[float] = []
    nontap_ms: list[float] = []
    tap_ms: list[float] = []
    for i in range(num_frames):
        t0 = time.perf_counter()
        res = decoder.step(landmarks[i], present[i])
        dt = (time.perf_counter() - t0) * 1000.0
        all_ms.append(dt)
        if res.tap_detected:
            tap_ms.append(dt)
        else:
            nontap_ms.append(dt)

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(a.size),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "mean_ms": round(float(np.mean(a)), 3),
            "max_ms": round(float(np.max(a)), 3),
        }

    arr = np.asarray(all_ms, dtype=np.float64)
    return {
        "device": str(decoder.device),
        "is_v2_word_lm": decoder.is_v2_word_lm,
        "num_frames": num_frames,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "non_tap": _stats(nontap_ms),
        "tap_decode": _stats(tap_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate or benchmark GhostType TypeAnywhere v1.")
    parser.add_argument("--benchmark-local", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-frames", type=int, default=300)
    args = parser.parse_args()

    if args.benchmark_local:
        res = benchmark_local_latency(
            args.model_dir,
            num_frames=args.num_frames,
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        return

    if args.data_dir is None:
        parser.error("--data-dir is required unless --benchmark-local is set")
    motion_model, bert_model, tokenizer, _ = load_trained_models(args.model_dir, device=args.device)
    dev = next(motion_model.parameters()).device
    res = evaluate_split(args.data_dir, args.split, motion_model, bert_model, tokenizer, device=dev)
    print(json.dumps(res, indent=2))


# Re-export for convenience in tests
__all__ = [
    "PRINTABLE_TOKENS",
    "TOKEN_TO_PRINTABLE_IDX",
    "VOCAB_TOKENS",
    "benchmark_local_latency",
    "compute_cer",
    "compute_wer",
    "evaluate_split",
    "greedy_ctc_decode",
    "levenshtein_distance",
]

if __name__ == "__main__":
    main()
