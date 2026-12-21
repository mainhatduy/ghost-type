"""Streaming GhostTypeNeuralDecoder supporting v2 MotionWordT5 + v1 MotionBertForTyping."""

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
from transformers import BertConfig, T5Config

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
from research.typeanywhere_v1.word_lattice_decoder import (
    LatticeConfig,
    WordLatticeLMDecoder,
    compute_space_probs,
)
from research.typeanywhere_v1.word_lm_decoder import (
    DEFAULT_T5_NAME,
    MotionWordT5,
    build_event_descriptor,
    extract_event_kinematics,
    load_t5_tokenizer,
)

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "ghost-type" / "models" / "typeanywhere_v2"
LEGACY_V1_MODEL_DIR = Path.home() / ".cache" / "ghost-type" / "models" / "typeanywhere_v1"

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
    descriptor: np.ndarray | None = None  # (64,) for v2 MotionWordT5
    dt_frames: float = 10.0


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
) -> tuple[CausalMotionConformer, Any, Any, dict[str, Any]]:
    """Load trained Stage 1 + Stage 2 (v2 MotionWordT5 or v1 MotionBertForTyping) checkpoints."""
    mdir = Path(model_dir)
    if not mdir.exists() and mdir == DEFAULT_MODEL_DIR and LEGACY_V1_MODEL_DIR.exists():
        mdir = LEGACY_V1_MODEL_DIR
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
    motion_model.load_state_dict(s1_ckpt["state_dict"], strict=False)
    motion_model.eval()

    # Stage 2: v2.1/v2.2 WordLatticeLMDecoder if configured in metadata.json
    if meta.get("decoder_mode") == "word_lattice":
        raw_lat_cfg = meta.get("lattice_config", {})
        if isinstance(raw_lat_cfg, dict):
            valid_keys = set(LatticeConfig.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw_lat_cfg.items() if k in valid_keys}
            lat_cfg = LatticeConfig(**filtered)
        else:
            lat_cfg = LatticeConfig()
        lat_decoder = WordLatticeLMDecoder(
            cfg=lat_cfg,
            lm_model_name=str(meta.get("lattice_lm_name", "distilgpt2")),
            load_lm=bool(meta.get("lattice_load_lm", True)),
            device=dev,
        )
        return motion_model, lat_decoder, None, meta

    # Stage 2: v2.0 MotionWordT5 if present, else v1 MotionBertForTyping
    t5_path = mdir / "motion_t5.pt"
    tok_dir = mdir / "tokenizer"
    if t5_path.exists():
        s2_ckpt = torch.load(t5_path, map_location=dev, weights_only=True)
        t5_cfg_dict = s2_ckpt.get("t5_config")
        if t5_cfg_dict is not None:
            t5_cfg = T5Config.from_dict(t5_cfg_dict)
            lm_model: Any = MotionWordT5(t5_config=t5_cfg).to(dev)
        else:
            lm_model = MotionWordT5(
                pretrained_name=s2_ckpt.get("pretrained_name", DEFAULT_T5_NAME)
            ).to(dev)
        lm_model.load_state_dict(s2_ckpt["state_dict"])
        lm_model.eval()
        tokenizer = (
            load_t5_tokenizer(str(tok_dir))
            if tok_dir.exists()
            else load_t5_tokenizer(s2_ckpt.get("pretrained_name", DEFAULT_T5_NAME))
        )
        return motion_model, lm_model, tokenizer, meta

    s2_path = mdir / "motion_bert.pt"
    s2_ckpt = torch.load(s2_path, map_location=dev, weights_only=True)
    bert_cfg_dict = s2_ckpt.get("bert_config")
    if bert_cfg_dict is not None:
        bert_cfg = BertConfig.from_dict(bert_cfg_dict)
        bert_model: Any = MotionBertForTyping(bert_config=bert_cfg).to(dev)
    else:
        bert_name = s2_ckpt.get("pretrained_name", DEFAULT_BERT_NAME)
        bert_model = MotionBertForTyping(pretrained_name=bert_name).to(dev)
    bert_model.load_state_dict(s2_ckpt["state_dict"])
    bert_model.eval()

    tokenizer = (
        load_bert_tokenizer(str(tok_dir))
        if tok_dir.exists()
        else load_bert_tokenizer(s2_ckpt.get("pretrained_name", DEFAULT_BERT_NAME))
    )
    return motion_model, bert_model, tokenizer, meta


class GhostTypeNeuralDecoder:
    """Streaming keyboard-free decoder using Conformer + MotionWordT5 (v2) or BERT (v1)."""

    def __init__(
        self,
        motion_model: CausalMotionConformer,
        bert_model: Any,
        tokenizer: Any | None = None,
        *,
        device: torch.device | str = "cpu",
        tap_threshold: float = 0.25,
        event_threshold: float | None = None,
        min_tap_gap_frames: int = 4,
        aspect_ratio: float = 16.0 / 9.0,
        fps: float = 60.0,
        mirrored: bool = False,
        use_key_prior: bool = True,
        prior_alpha: float = 0.20,
        key_temp: float = 1.0,
        lambda_ctc: float = 0.25,
        max_compose_taps: int = 64,
        max_editable_words: int = 3,
        ctc_buffer_frames: int = 360,
        auto_redecode: bool = True,
    ) -> None:
        self.motion_model = motion_model
        self.bert_model = bert_model
        self.is_v2_word_lm = isinstance(bert_model, MotionWordT5)
        self.is_v2_lattice = isinstance(bert_model, WordLatticeLMDecoder)
        self.is_v2_motion = self.is_v2_word_lm or self.is_v2_lattice
        self.max_editable_words = int(max_editable_words)
        self.auto_redecode = bool(auto_redecode)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.tap_threshold = float(tap_threshold)
        self.event_threshold = (
            float(event_threshold) if event_threshold is not None else float(tap_threshold)
        )
        self.min_tap_gap_frames = int(min_tap_gap_frames)
        self.fps = float(fps)
        self.use_key_prior = bool(use_key_prior)
        self.prior_alpha = float(prior_alpha)
        self.key_temp = float(key_temp)
        self.lambda_ctc = float(lambda_ctc)
        self.max_compose_taps = int(max_compose_taps)

        self.motion_model.to(self.device).eval()
        self.bert_model.to(self.device).eval()

        include_desk_splay = int(getattr(self.motion_model, "input_dim", 665)) >= 665
        self.features = PalmInvariantMotionFeatures(
            aspect_ratio=aspect_ratio,
            fps=fps,
            mirrored=mirrored,
            include_desk_splay=include_desk_splay,
        )
        self.state: ConformerStreamState = self.motion_model.init_state(
            batch_size=1,
            device=self.device,
        )

        # Causal 2-frame history (store feat, tap_prob, ftap_probs, fcls_probs, key_logits)
        self._prob_hist: deque[tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]] = (
            deque(maxlen=3)
        )
        self._ctc_buf: deque[torch.Tensor] = deque(maxlen=ctc_buffer_frames)
        self._last_tap_frame: int = -100
        self._last_finger_frame: list[int] = [-100] * 10
        self._frame_idx: int = 0

        # Causal 60 Hz timestamp landmark resampler state (v2.3)
        self._prev_raw_ts: float | None = None
        self._prev_raw_landmarks: np.ndarray | None = None
        self._prev_raw_present: np.ndarray | None = None
        self._resampled_ts: float | None = None
        self._last_tap_prob: float = 0.0

        # Recent tap times for 3-finger simultaneous chord backspace detection
        self._recent_taps: deque[tuple[float, int]] = deque(maxlen=8)

        # Compose / commit buffers
        self.tap_buffer: list[TapEvent] = []
        self.compose_text: str = ""
        self.candidates: list[str] = []
        self.committed_text: str = ""
        self.last_finger: str = "—"
        self._cached_drift: tuple[tuple[float, float], tuple[float, float]] = (
            (0.0, 0.0),
            (0.0, 0.0),
        )
        self._taps_since_drift: int = 0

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
        motion_model, lm_model, tokenizer, meta = load_trained_models(model_dir, device=device)
        dev = next(motion_model.parameters()).device
        is_v2 = isinstance(lm_model, (MotionWordT5, WordLatticeLMDecoder))
        default_th = (
            0.25 if isinstance(lm_model, WordLatticeLMDecoder) else (0.18 if is_v2 else 0.35)
        )
        th = (
            float(tap_threshold)
            if tap_threshold is not None
            else float(meta.get("optimal_tap_threshold", meta.get("event_threshold", default_th)))
        )
        ev_th = float(meta.get("event_threshold", th))
        alpha = (
            float(prior_alpha)
            if prior_alpha is not None
            else float(meta.get("optimal_prior_alpha", 0.20))
        )
        return cls(
            motion_model=motion_model,
            bert_model=lm_model,
            tokenizer=tokenizer,
            device=dev,
            tap_threshold=th,
            event_threshold=ev_th,
            prior_alpha=alpha,
            key_temp=float(meta.get("optimal_key_temp", 1.0)),
            lambda_ctc=float(meta.get("optimal_lambda_ctc", 0.25)),
            mirrored=mirrored,
        )

    def set_mirrored(self, mirrored: bool) -> None:
        self.features.mirrored = bool(mirrored)

    def set_tap_threshold(self, threshold: float) -> None:
        val = float(np.clip(threshold, 0.05, 0.98))
        self.tap_threshold = val
        self.event_threshold = val

    def reset_stream(self) -> None:
        """Reset streaming feature/model state while preserving committed text."""
        self.features.reset()
        self.state = self.motion_model.init_state(batch_size=1, device=self.device)
        self._prob_hist.clear()
        self._ctc_buf.clear()
        self._recent_taps.clear()
        self._last_tap_frame = -100
        self._last_finger_frame = [-100] * 10
        self._frame_idx = 0
        self._prev_raw_ts = None
        self._prev_raw_landmarks = None
        self._prev_raw_present = None
        self._resampled_ts = None
        self._last_tap_prob = 0.0

    def clear_compose(self) -> None:
        self.tap_buffer.clear()
        self.compose_text = ""
        self.candidates = []
        self._ctc_buf.clear()
        self._cached_drift = ((0.0, 0.0), (0.0, 0.0))
        self._taps_since_drift = 0

    def clear_all(self) -> None:
        self.clear_compose()
        self.committed_text = ""
        self.last_finger = "—"

    def _redecode_compose(self) -> None:
        if not self.tap_buffer:
            self.compose_text = ""
            self.candidates = []
            return
        if self.is_v2_lattice:
            kp33 = np.stack([t.key_probs_33 for t in self.tap_buffer], axis=0)
            efp = np.stack([t.finger_probs for t in self.tap_buffer], axis=0)
            tp_arr = np.array([t.tap_prob for t in self.tap_buffer], dtype=np.float32)
            dt_arr = np.array([t.dt_frames for t in self.tap_buffer], dtype=np.float32)
            ctc_lp = (
                F.log_softmax(torch.stack(list(self._ctc_buf), dim=0).float(), dim=-1)
                if self._ctc_buf
                else None
            )
            # Run 2D drift self-calibration only on space taps or every 4th tap
            last_sp = float(compute_space_probs(kp33[-1:], efp[-1:])[0])
            recompute_drift = (
                self._taps_since_drift >= 4
                or last_sp >= self.bert_model.cfg.space_low
                or len(self.tap_buffer) == self.bert_model.cfg.min_drift_taps
            )
            if recompute_drift:
                cached_drift = None
                self._taps_since_drift = 0
            else:
                cached_drift = self._cached_drift
                self._taps_since_drift += 1

            res = self.bert_model.decode(
                kp33,
                efp,
                tp_arr,
                dt_arr,
                pre_text=self.committed_text,
                ctc_log_probs=ctc_lp,
                cached_drift=cached_drift,
                top_k=3,
            )
            self._cached_drift = (res["delta_l"], res["delta_r"])
            text = res["text"]
            cands = res["candidates"]

            # 3-word sliding retroactive re-correction: freeze older words into committed_text
            words = text.split()
            if len(words) > self.max_editable_words:
                sp_probs = compute_space_probs(kp33, efp)
                hi_spaces = [
                    i
                    for i, sp in enumerate(sp_probs)
                    if float(sp) >= self.bert_model.cfg.space_high
                ]
                n_freeze = len(words) - self.max_editable_words
                if len(hi_spaces) >= n_freeze:
                    frozen_words = " ".join(words[:n_freeze])
                    if self.committed_text and not self.committed_text.endswith(" "):
                        self.committed_text += " "
                    self.committed_text += frozen_words
                    cut_idx = hi_spaces[n_freeze - 1] + 1
                    cut_frame = self.tap_buffer[cut_idx - 1].frame
                    self.tap_buffer = self.tap_buffer[cut_idx:]
                    # Trim CTC buffer frames strictly earlier than the frozen boundary
                    keep_frames = max(1, self._frame_idx - cut_frame)
                    if len(self._ctc_buf) > keep_frames:
                        self._ctc_buf = deque(
                            list(self._ctc_buf)[-keep_frames:],
                            maxlen=self._ctc_buf.maxlen,
                        )
                    text = " ".join(words[n_freeze:])
                    cands = [
                        " ".join(c.split()[n_freeze:]) if len(c.split()) > n_freeze else c
                        for c in cands
                    ]

            self.candidates = cands
            self.compose_text = text
            return

        if self.is_v2_word_lm:
            descs = np.stack([t.descriptor for t in self.tap_buffer if t.descriptor is not None])
            ctc_lp = (
                F.log_softmax(torch.stack(list(self._ctc_buf), dim=0).float(), dim=-1)
                if self._ctc_buf
                else None
            )
            cands = self.bert_model.decode_word_candidates(
                self.tokenizer,
                self.committed_text,
                descs,
                ctc_log_probs=ctc_lp,
                num_beams=4,
                top_k=3,
                lambda_ctc=self.lambda_ctc,
                device=self.device,
            )
            self.candidates = cands
            self.compose_text = cands[0] if cands else ""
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

    def _step_tick(
        self,
        landmarks_frame: np.ndarray,
        present_frame: np.ndarray,
        ts: float,
    ) -> DecodeStepResult:
        """Advance the causal 60 Hz feature + Conformer + tap decoder by exactly one tick."""
        t0 = time.perf_counter()
        frame_idx = self._frame_idx
        self._frame_idx += 1

        feat = self.features.step(landmarks_frame, present_frame)
        feat_t = torch.from_numpy(feat).to(self.device).unsqueeze(0)
        outputs, self.state = self.motion_model.step(feat_t, self.state)

        tap_prob = float(torch.sigmoid(outputs["tap_logits"][0]).item())
        if "finger_tap_logits" in outputs:
            ftap_probs = torch.sigmoid(outputs["finger_tap_logits"][0].float()).cpu().numpy()
        else:
            ftap_probs = np.full(10, tap_prob, dtype=np.float32)
        finger_probs = F.softmax(outputs["finger_logits"][0].float(), dim=-1).cpu().numpy()
        key_logits = outputs["key_logits"][0].float().cpu().numpy()
        self._ctc_buf.append(outputs["ctc_logits"][0].detach())

        self._prob_hist.append((feat, tap_prob, ftap_probs, finger_probs, key_logits))

        tap_detected = False
        tap_event: TapEvent | None = None
        backspace_chord = False
        events: list[str] = []

        if len(self._prob_hist) >= 3:
            _, p_prev, ft_prev, _, _ = self._prob_hist[-3]
            feat_mid, p_mid, ft_mid, f_mid, k_mid = self._prob_hist[-2]
            _, p_curr, ft_curr, _, _ = self._prob_hist[-1]
            peak_frame = frame_idx - 1

            # Per-finger causal peak detection with zero cross-finger suppression (v2)
            new_taps: list[tuple[int, float, np.ndarray]] = []
            if self.is_v2_motion:
                for f in range(10):
                    pm = float(ft_mid[f])
                    if (
                        pm >= self.event_threshold
                        and pm >= float(ft_prev[f])
                        and pm > float(ft_curr[f])
                        and (peak_frame - self._last_finger_frame[f]) >= self.min_tap_gap_frames
                    ):
                        self._last_finger_frame[f] = peak_frame
                        ft_s = float(ft_mid.sum())
                        ft_n = ft_mid / ft_s if ft_s > 1e-8 else np.full(10, 0.1, dtype=np.float32)
                        ev_fp = 0.5 * f_mid + 0.5 * ft_n
                        ev_fp = (ev_fp / max(float(ev_fp.sum()), 1e-8)).astype(np.float32)
                        new_taps.append((f, pm, ev_fp))
            elif (
                p_mid >= self.tap_threshold
                and p_mid >= p_prev
                and p_mid > p_curr
                and (peak_frame - self._last_tap_frame) >= self.min_tap_gap_frames
            ):
                self._last_tap_frame = peak_frame
                fid = int(np.argmax(f_mid))
                new_taps.append((fid, p_mid, f_mid.astype(np.float32)))

            if new_taps:
                kp33 = key_logits_to_printable_probs(k_mid)
                raw_key_idx = int(np.argmax(k_mid))
                raw_token = VOCAB_TOKENS[raw_key_idx]
                for fid, prob_val, ev_fp in new_taps:
                    fname = FINGER_NAMES[fid]
                    self.last_finger = fname
                    self._recent_taps.append((ts, fid))
                    recent_fingers = {
                        f for t_prev, f in self._recent_taps if (ts - t_prev) <= 0.035
                    }
                    if _LEFT_CHORD.issubset(recent_fingers) or _RIGHT_CHORD.issubset(
                        recent_fingers
                    ):
                        backspace_chord = True
                        self._recent_taps.clear()
                        self.backspace()
                        events.append("chord_backspace")
                    elif not self.is_v2_motion and raw_key_idx == _BACKSPACE_KEY_IDX:
                        self.backspace()
                        events.append("backspace")
                    else:
                        dt_frames = float(max(peak_frame - self._last_tap_frame, 1))
                        if self._last_tap_frame < 0:
                            dt_frames = 12.0
                        self._last_tap_frame = peak_frame
                        desc: np.ndarray | None = None
                        if self.is_v2_word_lm:
                            kin = extract_event_kinematics(feat_mid[None, :], 0, fid, dt_frames)
                            desc = build_event_descriptor(
                                ev_fp,
                                ft_mid,
                                kp33,
                                kin,
                                key_gate=1.0 if self.use_key_prior else 0.0,
                                key_temp=self.key_temp,
                            )
                        tap_detected = True
                        tap_event = TapEvent(
                            frame=peak_frame,
                            timestamp_s=ts,
                            finger_id=fid,
                            finger_name=fname,
                            tap_prob=prob_val,
                            finger_probs=ev_fp,
                            key_probs_33=kp33,
                            raw_token=raw_token,
                            descriptor=desc,
                            dt_frames=dt_frames,
                        )
                        self.tap_buffer.append(tap_event)
                        if len(self.tap_buffer) > self.max_compose_taps:
                            self.tap_buffer = self.tap_buffer[-self.max_compose_taps :]
                        events.append(f"tap:{fname}:{PRINTABLE_TOKENS[int(np.argmax(kp33))]}")
                if tap_detected and self.auto_redecode:
                    self._redecode_compose()

        self._last_tap_prob = tap_prob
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

    @torch.no_grad()
    def step(
        self,
        landmarks_frame: np.ndarray,
        present_frame: np.ndarray,
        *,
        timestamp_s: float | None = None,
    ) -> DecodeStepResult:
        """Process one camera frame `(2, 21, 3)` + `(2,)` with causal 60 Hz resampling."""
        lm_now = np.asarray(landmarks_frame, dtype=np.float32)
        pr_now = np.asarray(present_frame, dtype=bool)
        if timestamp_s is None:
            return self._step_tick(lm_now, pr_now, self._frame_idx / self.fps)

        ts_now = float(timestamp_s)
        prev_ts = self._prev_raw_ts
        prev_lm = self._prev_raw_landmarks
        prev_pr = self._prev_raw_present
        if prev_ts is None or prev_lm is None or prev_pr is None:
            self._prev_raw_ts = ts_now
            self._prev_raw_landmarks = lm_now.copy()
            self._prev_raw_present = pr_now.copy()
            self._resampled_ts = ts_now
            return self._step_tick(lm_now, pr_now, ts_now)

        dt_raw = ts_now - prev_ts
        if dt_raw <= 0.004 or dt_raw >= 0.250 or (0.014 <= dt_raw <= 0.020):
            # Discontinuity or native ~60 Hz cadence: run one direct tick with zero overhead
            self._prev_raw_ts = ts_now
            self._prev_raw_landmarks = lm_now.copy()
            self._prev_raw_present = pr_now.copy()
            self._resampled_ts = ts_now
            return self._step_tick(lm_now, pr_now, ts_now)

        t0 = time.perf_counter()
        tick_dt = 1.0 / self.fps
        if self._resampled_ts is None:
            self._resampled_ts = prev_ts
        next_ts = self._resampled_ts + tick_dt
        sub_results: list[DecodeStepResult] = []
        while next_ts <= ts_now + 1e-6 and len(sub_results) < 4:
            alpha = float(np.clip((next_ts - prev_ts) / dt_raw, 0.0, 1.0))
            interp_lm = np.zeros_like(lm_now)
            interp_pr = np.zeros(2, dtype=bool)
            for h in range(2):
                p0 = bool(prev_pr[h])
                p1 = bool(pr_now[h])
                if p0 and p1:
                    interp_lm[h] = (1.0 - alpha) * prev_lm[h] + alpha * lm_now[h]
                    interp_pr[h] = True
                elif p0 and alpha < 0.5:
                    interp_lm[h] = prev_lm[h]
                    interp_pr[h] = True
                elif p1 and alpha >= 0.5:
                    interp_lm[h] = lm_now[h]
                    interp_pr[h] = True
            sub_results.append(self._step_tick(interp_lm, interp_pr, next_ts))
            self._resampled_ts = next_ts
            next_ts += tick_dt

        # Avoid stalling behind after extreme frame drop (>4 ticks)
        if (ts_now - self._resampled_ts) > 4.0 * tick_dt:
            self._resampled_ts = ts_now

        self._prev_raw_ts = ts_now
        self._prev_raw_landmarks = lm_now.copy()
        self._prev_raw_present = pr_now.copy()

        if not sub_results:
            return DecodeStepResult(
                frame=max(self._frame_idx - 1, 0),
                tap_detected=False,
                tap_event=None,
                tap_prob=self._last_tap_prob,
                last_finger=self.last_finger,
                compose_text=self.compose_text,
                candidates=list(self.candidates),
                committed_text=self.committed_text,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backspace_chord=False,
                events=[],
            )

        last_res = sub_results[-1]
        any_tap = any(r.tap_detected for r in sub_results)
        any_bs = any(r.backspace_chord for r in sub_results)
        last_tap_ev = next((r.tap_event for r in reversed(sub_results) if r.tap_event), None)
        merged_events = [ev for r in sub_results for ev in r.events]
        return DecodeStepResult(
            frame=last_res.frame,
            tap_detected=any_tap,
            tap_event=last_tap_ev,
            tap_prob=last_res.tap_prob,
            last_finger=last_res.last_finger,
            compose_text=last_res.compose_text,
            candidates=last_res.candidates,
            committed_text=last_res.committed_text,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backspace_chord=any_bs,
            events=merged_events,
        )
