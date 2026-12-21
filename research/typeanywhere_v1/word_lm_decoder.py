"""Word-level Seq2Seq LM (MotionWordT5 on google/flan-t5-small) + CTC beam rescorer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from research.sim_v1.keyboard import VOCAB_TOKENS
from research.typeanywhere_v1.dataset import (
    NUM_FINGERS,
    NUM_PRINTABLE_CLASSES,
    PRINTABLE_TOKENS,
)
from research.typeanywhere_v1.features import PER_HAND_DIM, PTS_DEV_OFFSET, WRIST_DISP_OFFSET

DEFAULT_T5_NAME = "google/flan-t5-small"
EVENT_FEATURE_DIM = 64  # 10 + 10 + 1 + 33 + 10

_TIP_INDICES = (4, 8, 12, 16, 20)
_ALLOWED_CHARS = set("abcdefghijklmnopqrstuvwxyz .,?'!-")
_TOKEN_TO_CTC = {tok: i + 1 for i, tok in enumerate(VOCAB_TOKENS)}
_LOG_33 = math.log(NUM_PRINTABLE_CLASSES)


def sanitize_decoded_text(text: str) -> str:
    """Sanitize generated T5 text to lowercase printable VOCAB_TOKENS characters."""
    out = []
    for ch in text.lower():
        if ch in _ALLOWED_CHARS:
            out.append(ch)
        elif ch == "\n" or ch == "\t":
            out.append(" ")
    return " ".join("".join(out).split())


def text_to_ctc_targets(text: str) -> list[int]:
    """Map lowercase string to 1-indexed CTC target token IDs."""
    ids: list[int] = []
    for ch in text:
        tok = "space" if ch == " " else ch
        idx = _TOKEN_TO_CTC.get(tok)
        if idx is not None:
            ids.append(idx)
    return ids


def extract_event_kinematics(
    features: np.ndarray,
    frame: int,
    finger_id: int,
    delta_t_frames: float,
) -> np.ndarray:
    """Extract 10-dim kinematic cue vector for a detected event from `(T, 621)` features.

    Layout: `[pts_dev(3), pts_local(3), wrist_disp(3), log1p(delta_t_frames / 6.0)(1)]`.
    """
    t = int(np.clip(frame, 0, max(features.shape[0] - 1, 0)))
    fid = int(np.clip(finger_id, 0, NUM_FINGERS - 1))
    hand = 0 if fid < 5 else 1
    # Left finger_id 0=pinky..4=thumb -> tip order thumb=4, index=8, middle=12, ring=16, pinky=20
    tip_slot = (4 - fid) if hand == 0 else (fid - 5)
    tip_j = _TIP_INDICES[int(np.clip(tip_slot, 0, 4))]
    h_off = hand * PER_HAND_DIM

    pts_local = features[t, h_off + tip_j * 3 : h_off + tip_j * 3 + 3]
    d_start = h_off + PTS_DEV_OFFSET + tip_j * 3
    pts_dev = features[t, d_start : d_start + 3]
    wrist_disp = features[t, h_off + WRIST_DISP_OFFSET : h_off + WRIST_DISP_OFFSET + 3]
    dt_feat = math.log1p(max(float(delta_t_frames), 0.0) / 6.0)

    out = np.zeros(10, dtype=np.float32)
    out[0:3] = pts_dev
    out[3:6] = pts_local
    out[6:9] = wrist_disp
    out[9] = dt_feat
    return out


def build_event_descriptor(
    event_finger_probs: np.ndarray,
    per_finger_tap_probs: np.ndarray,
    key_probs_33: np.ndarray,
    kinematic_cues: np.ndarray,
    *,
    key_gate: float = 1.0,
    key_temp: float = 1.0,
) -> np.ndarray:
    """Build 64-dim entropy-gated soft motion event descriptor (E3 + E4).

    Layout:
      - `event_finger_probs` (10)
      - `per_finger_tap_probs` (10) + `max_tap_prob` (1)
      - `gated_centered_lkp` (33): `eff_gate * clamp(log_kp / key_temp - mean, -5, 5)`
      - `kinematic_cues` (10)
    """
    fp = np.asarray(event_finger_probs, dtype=np.float32).reshape(NUM_FINGERS)
    ftp = np.asarray(per_finger_tap_probs, dtype=np.float32).reshape(NUM_FINGERS)
    max_tp = np.array([float(np.max(ftp))], dtype=np.float32)

    kp_raw = np.asarray(key_probs_33, dtype=np.float32).reshape(NUM_PRINTABLE_CLASSES)
    kp = np.clip(kp_raw, 1e-6, 1.0)
    kp = kp / max(float(kp.sum()), 1e-8)
    log_kp = np.log(kp)
    norm_entropy = float(-np.sum(kp * log_kp) / _LOG_33)
    eff_gate = float(key_gate) * float(np.clip(1.0 - norm_entropy, 0.0, 1.0))

    temp = max(float(key_temp), 0.1)
    scaled = log_kp / temp
    centered = np.clip(scaled - float(scaled.mean()), -5.0, 5.0)
    gated_lkp = (eff_gate * centered).astype(np.float32)

    kin = np.asarray(kinematic_cues, dtype=np.float32).reshape(10)
    return np.concatenate([fp, ftp, max_tp, gated_lkp, kin], axis=0).astype(np.float32)


def pack_event_descriptors_torch(
    event_finger_probs: torch.Tensor,
    per_finger_tap_probs: torch.Tensor,
    key_probs_33: torch.Tensor,
    kinematic_cues: torch.Tensor,
    *,
    key_gate: torch.Tensor | float = 1.0,
    key_temp: float = 1.0,
) -> torch.Tensor:
    """Differentiable batched 64-dim event descriptor builder on `(B, M, ...)`."""
    max_tp = per_finger_tap_probs.max(dim=-1, keepdim=True).values
    kp = key_probs_33.clamp(min=1e-6, max=1.0)
    kp = kp / kp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_kp = kp.log()
    norm_entropy = -(kp * log_kp).sum(dim=-1, keepdim=True) / _LOG_33
    conf = (1.0 - norm_entropy).clamp(min=0.0, max=1.0)
    if isinstance(key_gate, (float, int)):
        gate = float(key_gate)
    else:
        gate = key_gate.to(kp.dtype).view(-1, 1, 1)
    eff_gate = gate * conf

    scaled = log_kp / max(float(key_temp), 0.1)
    centered = (scaled - scaled.mean(dim=-1, keepdim=True)).clamp(-5.0, 5.0)
    gated_lkp = eff_gate * centered
    return torch.cat(
        [event_finger_probs, per_finger_tap_probs, max_tp, gated_lkp, kinematic_cues],
        dim=-1,
    )


def score_ctc_per_char(
    ctc_log_probs: torch.Tensor,
    text: str,
) -> float:
    """Compute `-F.ctc_loss` per character for a candidate string on `(T_span, 35)`."""
    targets = text_to_ctc_targets(text)
    if not targets or ctc_log_probs.shape[0] < len(targets):
        return -10.0
    t_len = ctc_log_probs.shape[0]
    tgt_t = torch.tensor(targets, dtype=torch.long, device=ctc_log_probs.device)
    lp = ctc_log_probs.float().unsqueeze(1)  # (T, 1, C)
    in_len = torch.tensor([t_len], dtype=torch.long, device=ctc_log_probs.device)
    tgt_len = torch.tensor([len(targets)], dtype=torch.long, device=ctc_log_probs.device)
    loss = F.ctc_loss(lp, tgt_t, in_len, tgt_len, blank=0, reduction="sum", zero_infinity=True)
    if not torch.isfinite(loss):
        return -10.0
    return float(-loss.item()) / float(len(targets))


class MotionEventAdapter(nn.Module):
    """Project 64-dim soft motion events into T5 d_model space."""

    def __init__(self, in_dim: int = EVENT_FEATURE_DIM, d_model: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.motion_type_emb = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        return self.net(events) + self.motion_type_emb


class MotionWordT5(nn.Module):
    """Word-level Seq2Seq LM wrapping google/flan-t5-small over soft motion events."""

    def __init__(
        self,
        pretrained_name: str | None = DEFAULT_T5_NAME,
        *,
        t5_config: T5Config | None = None,
        event_dim: int = EVENT_FEATURE_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if t5_config is not None:
            self.t5 = T5ForConditionalGeneration(t5_config)
            self.pretrained_name = pretrained_name or "custom"
        elif pretrained_name is not None:
            self.t5 = T5ForConditionalGeneration.from_pretrained(pretrained_name)
            self.pretrained_name = pretrained_name
        else:
            raise ValueError("Provide either pretrained_name or t5_config")

        self.d_model = int(self.t5.config.d_model)
        self.event_dim = event_dim
        self.adapter = MotionEventAdapter(in_dim=event_dim, d_model=self.d_model, dropout=dropout)
        self.sep_emb = nn.Parameter(torch.zeros(1, 1, self.d_model))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _build_fused_inputs(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = prefix_ids.shape[0]
        emb_dtype = self.t5.shared.weight.dtype
        prefix_embeds = self.t5.shared(prefix_ids)
        sep_embed = self.sep_emb.to(dtype=emb_dtype).expand(bsz, 1, -1)
        event_embeds = self.adapter(event_features.to(dtype=emb_dtype))

        inputs_embeds = torch.cat([prefix_embeds, sep_embed, event_embeds], dim=1)
        sep_mask = torch.ones((bsz, 1), dtype=prefix_mask.dtype, device=prefix_mask.device)
        attn_mask = torch.cat([prefix_mask, sep_mask, event_mask], dim=1)
        return inputs_embeds, attn_mask

    def forward(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        event_features: torch.Tensor,
        event_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> Any:
        inputs_embeds, attn_mask = self._build_fused_inputs(
            prefix_ids,
            prefix_mask,
            event_features,
            event_mask,
        )
        return self.t5(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            labels=labels,
        )

    @torch.no_grad()
    def decode_word_candidates(
        self,
        tokenizer: Any,
        pre_text: str,
        event_features: np.ndarray,
        *,
        ctc_log_probs: np.ndarray | torch.Tensor | None = None,
        num_beams: int = 4,
        top_k: int = 3,
        lambda_ctc: float = 0.25,
        device: torch.device | None = None,
    ) -> list[str]:
        """Beam-search word candidates with optional continuous-frame CTC rescoring."""
        m_len = int(event_features.shape[0])
        if m_len == 0:
            return []

        dev = device or next(self.parameters()).device
        was_training = self.training
        self.eval()

        prompt = f"context: {pre_text.strip().lower()}" if pre_text.strip() else "type: "
        enc = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
        )
        p_ids = enc["input_ids"].to(dev)
        p_mask = enc["attention_mask"].to(dev)
        ev_t = torch.from_numpy(event_features.astype(np.float32)).unsqueeze(0).to(dev)
        ev_mask = torch.ones((1, m_len), dtype=p_mask.dtype, device=dev)

        inputs_embeds, attn_mask = self._build_fused_inputs(p_ids, p_mask, ev_t, ev_mask)
        enc_outputs: BaseModelOutput = self.t5.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
        )

        n_beams = max(int(num_beams), 1)
        n_ret = min(n_beams, 4)
        max_new = max(8, int(m_len * 0.7) + 6)
        gen_out = self.t5.generate(
            encoder_outputs=enc_outputs,
            attention_mask=attn_mask,
            num_beams=n_beams,
            num_return_sequences=n_ret,
            max_new_tokens=max_new,
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True,
        )

        seqs = gen_out.sequences
        seq_scores = getattr(gen_out, "sequences_scores", None)

        ctc_t: torch.Tensor | None = None
        if ctc_log_probs is not None and lambda_ctc > 0.0:
            if isinstance(ctc_log_probs, np.ndarray):
                ctc_t = torch.from_numpy(ctc_log_probs.astype(np.float32)).to(dev)
            else:
                ctc_t = ctc_log_probs.to(dev).float()

        scored: dict[str, float] = {}
        for i in range(seqs.shape[0]):
            raw = tokenizer.decode(seqs[i], skip_special_tokens=True)
            cand = sanitize_decoded_text(raw)
            if not cand:
                continue
            t5_score = float(seq_scores[i].item()) if seq_scores is not None else -float(i) * 0.1
            total_score = t5_score
            if ctc_t is not None:
                total_score += float(lambda_ctc) * score_ctc_per_char(ctc_t, cand)
            if cand not in scored or total_score > scored[cand]:
                scored[cand] = total_score

        if was_training:
            self.train()

        if not scored:
            return []
        ordered = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        return [c for c, _ in ordered[:top_k]]


def load_t5_tokenizer(pretrained_name: str = DEFAULT_T5_NAME) -> Any:
    return AutoTokenizer.from_pretrained(pretrained_name)


__all__ = [
    "DEFAULT_T5_NAME",
    "EVENT_FEATURE_DIM",
    "PRINTABLE_TOKENS",
    "MotionEventAdapter",
    "MotionWordT5",
    "build_event_descriptor",
    "extract_event_kinematics",
    "load_t5_tokenizer",
    "pack_event_descriptors_torch",
    "sanitize_decoded_text",
    "score_ctc_per_char",
    "text_to_ctc_targets",
]
