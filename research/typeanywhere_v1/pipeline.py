"""Streaming GhostTypeNeuralDecoder combining Conformer + TypeAnywhere decoder."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertConfig

from research.sim_v1.keyboard import VOCAB_TOKENS
from research.sim_v1.persona import FINGER_NAMES
from research.typeanywhere_v1.contextual_decoder import (
    DEFAULT_BERT_NAME,
    MotionBertForTyping,
    build_prefix_ids,
    load_bert_tokenizer,
)
from research.typeanywhere_v1.dataset import NUM_PRINTABLE_CLASSES, PRINTABLE_TOKENS
from research.typeanywhere_v1.features import PalmInvariantMotionFeatures
from research.typeanywhere_v1.motion_model import CausalMotionConformer, ConformerStreamState

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "ghost-type" / "models" / "typeanywhere_v1"

# Indices of non-backspace tokens inside the 34-class key_logits vector
_PRINTABLE_KEY_INDICES = np.array(
    [i for i, tok in enumerate(VOCAB_TOKENS) if tok != "backspace"],
    dtype=np.int64,
)
_BACKSPACE_KEY_IDX = VOCAB_TOKENS.index("backspace")

# 3-finger simultaneous chord for hands-free backspace (either hand: index+middle+ring)
_LEFT_CHORD = {1, 2, 3}  # L_RING, L_MIDDLE, L_INDEX
_RIGHT_CHORD = {6, 7, 8}  # R_INDEX, R_MIDDLE, R_RING


@dataclass
class TapEvent:
    """Single detected tap emitted by the causal peak detector."""

    frame: int
    timestamp_s: float
    finger_id: int
    finger_name: str
    tap_prob: float
    finger_probs: np.ndarray  # (10,)
    key_probs_33: np.ndarray  # (33,)
    raw_token: str


@dataclass
class DecodeStepResult:
    """Structured result emitted per streaming frame."""

    frame: int
    tap_detected: bool
    tap_event: TapEvent | None
    tap_prob: float
    last_finger: str
    compose_text: str
    candidates: list[str]
    committed_text: str
    latency_ms: float
    backspace_chord: bool = False
    events: list[str] = field(default_factory=list)


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def key_logits_to_printable_probs(key_logits: np.ndarray) -> np.ndarray:
    """Convert 34-class key logits to 33-class printable probabilities."""
    exp_full = np.exp(key_logits - np.max(key_logits))
    probs_34 = exp_full / np.maximum(exp_full.sum(), 1e-12)
    probs_33 = probs_34[_PRINTABLE_KEY_INDICES]
    total = float(probs_33.sum())
    if total <= 1e-8:
        return np.full(NUM_PRINTABLE_CLASSES, 1.0 / NUM_PRINTABLE_CLASSES, dtype=np.float32)
    return (probs_33 / total).astype(np.float32)


def load_trained_models(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    *,
    device: torch.device | str = "auto",
) -> tuple[CausalMotionConformer, MotionBertForTyping, Any, dict[str, Any]]:
    """Load trained Stage 1 + Stage 2 checkpoints and tokenizer from `model_dir`."""
    mdir = Path(model_dir)
    dev = select_device(str(device)) if isinstance(device, str) else device

    meta_path = mdir / "metadata.json"
    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    # Stage 1: CausalMotionConformer
    s1_path = mdir / "motion_conformer.pt"
    s1_ckpt = torch.load(s1_path, map_location=dev, weights_only=True)
    s1_cfg = s1_ckpt.get("config", {})
    motion_model = CausalMotionConformer(**s1_cfg).to(dev)
    motion_model.load_state_dict(s1_ckpt["state_dict"])
    motion_model.eval()

    # Stage 2: MotionBertForTyping
    s2_path = mdir / "motion_bert.pt"
    s2_ckpt = torch.load(s2_path, map_location=dev, weights_only=True)
    bert_cfg_dict = s2_ckpt.get("bert_config")
    if bert_cfg_dict is not None:
        bert_cfg = BertConfig.from_dict(bert_cfg_dict)
        bert_model = MotionBertForTyping(bert_config=bert_cfg).to(dev)
    else:
        bert_name = s2_ckpt.get("pretrained_name", DEFAULT_BERT_NAME)
        bert_model = MotionBertForTyping(pretrained_name=bert_name).to(dev)
    bert_model.load_state_dict(s2_ckpt["state_dict"])
    bert_model.eval()

    # Tokenizer (local saved copy if available, else HuggingFace name)
    tok_dir = mdir / "tokenizer"
    tokenizer = (
        load_bert_tokenizer(str(tok_dir))
        if tok_dir.exists()
        else load_bert_tokenizer(s2_ckpt.get("pretrained_name", DEFAULT_BERT_NAME))
    )
    return motion_model, bert_model, tokenizer, meta


class GhostTypeNeuralDecoder:
    """Streaming keyboard-free decoder using causal Conformer + TypeAnywhere BERT."""

    def __init__(
        self,
        motion_model: CausalMotionConformer,
        bert_model: MotionBertForTyping,
        tokenizer: Any | None = None,
        *,
        device: torch.device | str = "cpu",
        tap_threshold: float = 0.50,
        min_tap_gap_frames: int = 5,
        aspect_ratio: float = 16.0 / 9.0,
        fps: float = 60.0,
        mirrored: bool = False,
        use_key_prior: bool = True,
        prior_alpha: float = 0.20,
        max_compose_taps: int = 48,
    ) -> None:
        self.motion_model = motion_model
        self.bert_model = bert_model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.tap_threshold = float(tap_threshold)
        self.min_tap_gap_frames = int(min_tap_gap_frames)
        self.fps = float(fps)
        self.use_key_prior = bool(use_key_prior)
        self.prior_alpha = float(prior_alpha)
        self.max_compose_taps = int(max_compose_taps)

        self.motion_model.to(self.device).eval()
        self.bert_model.to(self.device).eval()

        self.features = PalmInvariantMotionFeatures(
            aspect_ratio=aspect_ratio,
            fps=fps,
            mirrored=mirrored,
        )
        self.state: ConformerStreamState = self.motion_model.init_state(
            batch_size=1,
            device=self.device,
        )

        # 2-frame causal peak detector history: store (tap_prob, finger_probs, key_logits)
        self._prob_hist: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=3)
        self._last_tap_frame: int = -100
        self._frame_idx: int = 0

        # Recent tap times for 3-finger simultaneous chord backspace detection
        self._recent_taps: deque[tuple[float, int]] = deque(maxlen=8)

        # Compose / commit buffers
        self.tap_buffer: list[TapEvent] = []
        self.compose_text: str = ""
        self.candidates: list[str] = []
        self.committed_text: str = ""
        self.last_finger: str = "—"

    @classmethod
    def from_checkpoint_dir(
        cls,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        *,
        device: str = "auto",
        tap_threshold: float | None = None,
        prior_alpha: float | None = None,
        mirrored: bool = False,
    ) -> GhostTypeNeuralDecoder:
        motion_model, bert_model, tokenizer, meta = load_trained_models(model_dir, device=device)
        dev = next(motion_model.parameters()).device
        th = (
            float(tap_threshold)
            if tap_threshold is not None
            else float(meta.get("optimal_tap_threshold", 0.50))
        )
        alpha = (
            float(prior_alpha)
            if prior_alpha is not None
            else float(meta.get("optimal_prior_alpha", 0.20))
        )
        return cls(
            motion_model=motion_model,
            bert_model=bert_model,
            tokenizer=tokenizer,
            device=dev,
            tap_threshold=th,
            prior_alpha=alpha,
            mirrored=mirrored,
        )

    def set_mirrored(self, mirrored: bool) -> None:
        self.features.mirrored = bool(mirrored)

    def set_tap_threshold(self, threshold: float) -> None:
        self.tap_threshold = float(np.clip(threshold, 0.05, 0.98))

    def reset_stream(self) -> None:
        """Reset streaming feature/model state while preserving committed text."""
        self.features.reset()
        self.state = self.motion_model.init_state(batch_size=1, device=self.device)
        self._prob_hist.clear()
        self._recent_taps.clear()
        self._last_tap_frame = -100
        self._frame_idx = 0

    def clear_compose(self) -> None:
        self.tap_buffer.clear()
        self.compose_text = ""
        self.candidates = []

    def clear_all(self) -> None:
        self.clear_compose()
        self.committed_text = ""
        self.last_finger = "—"

    def _redecode_compose(self) -> None:
        if not self.tap_buffer:
            self.compose_text = ""
            self.candidates = []
            return
        fp = np.stack([t.finger_probs for t in self.tap_buffer], axis=0)
        kp = np.stack([t.key_probs_33 for t in self.tap_buffer], axis=0)
        prefix_ids = build_prefix_ids(
            self.tokenizer,
            self.committed_text,
            cls_token_id=self.bert_model.cls_token_id,
            sep_token_id=self.bert_model.sep_token_id,
        )
        cands = self.bert_model.decode_candidates(
            prefix_ids,
            fp,
            kp,
            top_k=3,
            use_key_prior=self.use_key_prior,
            prior_alpha=self.prior_alpha,
            device=self.device,
        )
        self.candidates = cands
        self.compose_text = cands[0] if cands else ""

    def commit(self, text: str | None = None) -> str:
        """Commit chosen candidate (or active compose phrase) to committed_text."""
        chosen = self.compose_text if text is None else text
        chosen = chosen.strip()
        if chosen:
            if self.committed_text and not self.committed_text.endswith(" "):
                self.committed_text += " "
            self.committed_text += chosen
        self.clear_compose()
        return self.committed_text

    def backspace(self) -> None:
        """Delete last tap from compose buffer, or last char from committed text."""
        if self.tap_buffer:
            self.tap_buffer.pop()
            self._redecode_compose()
        elif self.committed_text:
            self.committed_text = self.committed_text[:-1]

    @torch.no_grad()
    def step(
        self,
        landmarks_frame: np.ndarray,
        present_frame: np.ndarray,
        *,
        timestamp_s: float | None = None,
    ) -> DecodeStepResult:
        """Process one 60 FPS frame `(2, 21, 3)` + `(2,)` causally."""
        t0 = time.perf_counter()
        frame_idx = self._frame_idx
        self._frame_idx += 1
        ts = timestamp_s if timestamp_s is not None else frame_idx / self.fps

        feat = self.features.step(landmarks_frame, present_frame)
        feat_t = torch.from_numpy(feat).to(self.device).unsqueeze(0)
        outputs, self.state = self.motion_model.step(feat_t, self.state)

        tap_prob = float(torch.sigmoid(outputs["tap_logits"][0]).item())
        finger_probs = F.softmax(outputs["finger_logits"][0].float(), dim=-1).cpu().numpy()
        key_logits = outputs["key_logits"][0].float().cpu().numpy()

        self._prob_hist.append((tap_prob, finger_probs, key_logits))

        tap_detected = False
        tap_event: TapEvent | None = None
        backspace_chord = False
        events: list[str] = []

        # Strictly causal 2-frame peak detector: check if previous frame (hist[-2])
        # is a local maximum >= tap_threshold and separated from the last detected tap.
        if len(self._prob_hist) >= 3:
            p_prev, _, _ = self._prob_hist[-3]
            p_mid, f_mid, k_mid = self._prob_hist[-2]
            p_curr, _, _ = self._prob_hist[-1]
            peak_frame = frame_idx - 1
            if (
                p_mid >= self.tap_threshold
                and p_mid >= p_prev
                and p_mid > p_curr
                and (peak_frame - self._last_tap_frame) >= self.min_tap_gap_frames
            ):
                self._last_tap_frame = peak_frame
                fid = int(np.argmax(f_mid))
                fname = FINGER_NAMES[fid]
                self.last_finger = fname
                raw_key_idx = int(np.argmax(k_mid))
                raw_token = VOCAB_TOKENS[raw_key_idx]
                kp33 = key_logits_to_printable_probs(k_mid)

                # Track recent taps for 3-finger simultaneous chord backspace (<= 35 ms)
                self._recent_taps.append((ts, fid))
                recent_fingers = {f for t_prev, f in self._recent_taps if (ts - t_prev) <= 0.035}
                if _LEFT_CHORD.issubset(recent_fingers) or _RIGHT_CHORD.issubset(recent_fingers):
                    backspace_chord = True
                    self._recent_taps.clear()
                    self.backspace()
                    events.append("chord_backspace")
                elif raw_key_idx == _BACKSPACE_KEY_IDX:
                    self.backspace()
                    events.append("backspace")
                else:
                    tap_detected = True
                    tap_event = TapEvent(
                        frame=peak_frame,
                        timestamp_s=ts,
                        finger_id=fid,
                        finger_name=fname,
                        tap_prob=p_mid,
                        finger_probs=f_mid.astype(np.float32),
                        key_probs_33=kp33,
                        raw_token=raw_token,
                    )
                    self.tap_buffer.append(tap_event)
                    if len(self.tap_buffer) > self.max_compose_taps:
                        self.tap_buffer = self.tap_buffer[-self.max_compose_taps :]
                    self._redecode_compose()
                    events.append(f"tap:{fname}:{PRINTABLE_TOKENS[int(np.argmax(kp33))]}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DecodeStepResult(
            frame=frame_idx,
            tap_detected=tap_detected,
            tap_event=tap_event,
            tap_prob=tap_prob,
            last_finger=self.last_finger,
            compose_text=self.compose_text,
            candidates=list(self.candidates),
            committed_text=self.committed_text,
            latency_ms=latency_ms,
            backspace_chord=backspace_chord,
            events=events,
        )
