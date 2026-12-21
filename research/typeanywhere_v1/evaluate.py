"""Evaluation suite (CER, WER, Tap F1, Finger Acc) and local latency benchmark."""

from __future__ import annotations

import argparse
import json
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
from research.typeanywhere_v1.motion_model import CausalMotionConformer
from research.typeanywhere_v1.pipeline import (
    DEFAULT_MODEL_DIR,
    GhostTypeNeuralDecoder,
    key_logits_to_printable_probs,
    load_trained_models,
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


def benchmark_local_latency(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    *,
    num_frames: int = 300,
    warmup: int = 20,
    device: str = "auto",
) -> dict[str, Any]:
    """Measure streaming per-frame `step()` latency p50/p95 ms on this machine."""
    decoder = GhostTypeNeuralDecoder.from_checkpoint_dir(model_dir, device=device)
    rng = np.random.default_rng(1234)
    landmarks = rng.uniform(0.25, 0.75, size=(num_frames, 2, 21, 3)).astype(np.float32)
    landmarks[..., 2] = rng.normal(0.0, 0.02, size=(num_frames, 2, 21)).astype(np.float32)
    present = np.ones((num_frames, 2), dtype=bool)

    for i in range(warmup):
        decoder.step(landmarks[i % num_frames], present[i % num_frames])

    decoder.reset_stream()
    decoder.clear_all()
    times_ms: list[float] = []
    for i in range(num_frames):
        t0 = time.perf_counter()
        decoder.step(landmarks[i], present[i])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": str(decoder.device),
        "num_frames": num_frames,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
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
