"""Offline Desk View video diagnostic CLI for GhostType v2.3.

Extracts MediaPipe hand landmarks from a `.mov`/`.mp4` recording, runs
`GhostTypeNeuralDecoder.step(..., timestamp_s=...)` with causal 60 Hz resampling,
prints tap/FPS/text diagnostics, and optionally saves the extracted landmark stream
as `.npz` for offline replay.

Usage:
    uv run python -m poc.desk_view.diagnose_video path/to/recording.mov --save-npz out.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from research.typeanywhere_v1.pipeline import DEFAULT_MODEL_DIR, GhostTypeNeuralDecoder


def _extract_landmarks_from_video(video_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read video frames with OpenCV and extract `(T, 2, 21, 3)` hands via MediaPipe."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "diagnose_video requires `opencv-python` and `mediapipe`. "
            "Install them in your local env or pass `--npz`."
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0:
        fps = 30.0

    mp_hands = mp.solutions.hands
    landmarks_list: list[np.ndarray] = []
    present_list: list[np.ndarray] = []
    ts_list: list[float] = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    ) as hands:
        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            ts = pos_ms / 1000.0 if pos_ms > 0.0 else (idx / fps)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = hands.process(frame_rgb)

            lm_frame = np.zeros((2, 21, 3), dtype=np.float32)
            pr_frame = np.zeros(2, dtype=bool)
            if result.multi_hand_landmarks:
                for hi, hand_lms in enumerate(result.multi_hand_landmarks[:2]):
                    for ji, p in enumerate(hand_lms.landmark):
                        lm_frame[hi, ji, 0] = p.x
                        lm_frame[hi, ji, 1] = p.y
                        lm_frame[hi, ji, 2] = p.z
                    pr_frame[hi] = True

            landmarks_list.append(lm_frame)
            present_list.append(pr_frame)
            ts_list.append(ts)
            idx += 1

    cap.release()
    if not landmarks_list:
        return (
            np.zeros((0, 2, 21, 3), dtype=np.float32),
            np.zeros((0, 2), dtype=bool),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.stack(landmarks_list, axis=0),
        np.stack(present_list, axis=0),
        np.asarray(ts_list, dtype=np.float64),
    )


def run_diagnostic(
    landmarks: np.ndarray,
    present: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    device: str = "auto",
    mirrored: bool = False,
    tap_threshold: float | None = None,
) -> dict[str, Any]:
    """Run GhostTypeNeuralDecoder offline on a timestamped landmark stream."""
    decoder = GhostTypeNeuralDecoder.from_checkpoint_dir(
        model_dir,
        device=device,
        mirrored=mirrored,
        tap_threshold=tap_threshold,
    )
    n = int(landmarks.shape[0])
    taps = 0
    max_tap_prob = 0.0
    finger_counts: dict[str, int] = {}
    dts = np.diff(timestamps_s) if n > 1 else np.zeros(0, dtype=np.float64)
    est_fps = float(1.0 / np.median(dts)) if dts.size > 0 and np.median(dts) > 0 else 0.0

    z_vals = landmarks[present][..., 2] if bool(np.any(present)) else np.zeros(1, dtype=np.float32)
    for i in range(n):
        res = decoder.step(landmarks[i], present[i], timestamp_s=float(timestamps_s[i]))
        max_tap_prob = max(max_tap_prob, float(res.tap_prob))
        if res.tap_detected and res.tap_event is not None:
            taps += 1
            fn = res.tap_event.finger_name
            finger_counts[fn] = finger_counts.get(fn, 0) + 1

    final_text = (decoder.committed_text + " " + decoder.compose_text).strip()
    return {
        "num_frames": n,
        "estimated_fps": round(est_fps, 2),
        "hands_visible_ratio": round(float(present.any(axis=1).mean()) if n else 0.0, 3),
        "z_std": round(float(np.std(z_vals)), 5),
        "z_p5": round(float(np.percentile(z_vals, 5)), 5),
        "z_p95": round(float(np.percentile(z_vals, 95)), 5),
        "taps_detected": taps,
        "max_tap_prob": round(max_tap_prob, 4),
        "finger_counts": finger_counts,
        "decoded_text": final_text,
        "candidates": list(decoder.candidates),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Desk View diagnostic CLI for GhostType.")
    parser.add_argument("input", type=Path, help="Input .mov/.mp4 video or saved .npz capture.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mirrored", action="store_true")
    parser.add_argument("--tap-threshold", type=float, default=None)
    parser.add_argument("--save-npz", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.input.suffix.lower() == ".npz":
        with np.load(args.input, allow_pickle=False) as d:
            landmarks = d["landmarks"]
            present = d["present"]
            timestamps_s = d["timestamps_s"]
    else:
        landmarks, present, timestamps_s = _extract_landmarks_from_video(args.input)
        if args.save_npz is not None:
            args.save_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.save_npz,
                landmarks=landmarks.astype(np.float32),
                present=present.astype(bool),
                timestamps_s=timestamps_s.astype(np.float64),
            )

    summary = run_diagnostic(
        landmarks,
        present,
        timestamps_s,
        model_dir=args.model_dir,
        device=args.device,
        mirrored=args.mirrored,
        tap_threshold=args.tap_threshold,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
