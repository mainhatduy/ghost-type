"""Streaming CausalMotionConformer for multi-task hand-motion decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.typeanywhere_v1.dataset import (
    NUM_CTC_CLASSES,
    NUM_FINGERS,
    NUM_KEY_CLASSES,
)
from research.typeanywhere_v1.features import FEATURE_DIM


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal 1D depthwise convolution with explicit left-padding/state cache."""

    def __init__(self, channels: int, kernel_size: int = 9) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            padding=0,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Batch forward on `(B, T, C)`."""
        xc = x.transpose(1, 2)  # (B, C, T)
        xp = F.pad(xc, (self.pad, 0))
        return self.conv(xp).transpose(1, 2)

    def step(self, x_t: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-frame causal step. `x_t`: `(B, C)`, `cache`: `(B, C, pad)`."""
        buf = torch.cat([cache, x_t.unsqueeze(-1)], dim=-1)  # (B, C, kernel_size)
        out = self.conv(buf).squeeze(-1)  # (B, C)
        new_cache = buf[:, :, 1:].contiguous() if self.pad > 0 else cache
        return out, new_cache


class CausalLocalAttention(nn.Module):
    """Causal multi-head self-attention restricted to a left-context window."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 7,
        window_size: int = 96,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def _causal_window_mask(self, t_len: int, device: torch.device) -> torch.Tensor:
        """Return `(T, T)` bool mask where True = allowed to attend."""
        idx = torch.arange(t_len, device=device)
        diff = idx[:, None] - idx[None, :]
        return (diff >= 0) & (diff < self.window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Batch forward on `(B, T, D)`."""
        bsz, t_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, t_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = self._causal_window_mask(t_len, x.device)
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e4)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, t_len, self.d_model)
        return self.out_proj(out)

    def step(
        self,
        x_t: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-frame causal step with rolling KV cache.

        `x_t`: `(B, D)`, `k_cache`/`v_cache`: `(B, H, L, Dh)` where `L <= window_size - 1`.
        """
        bsz = x_t.shape[0]
        qkv = self.qkv(x_t).view(bsz, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)  # (B, H, Dh)
        q = q.unsqueeze(2)  # (B, H, 1, Dh)
        k_cat = torch.cat([k_cache, k.unsqueeze(2)], dim=2)
        v_cat = torch.cat([v_cache, v.unsqueeze(2)], dim=2)
        if k_cat.shape[2] > self.window_size:
            k_cat = k_cat[:, :, -self.window_size :, :].contiguous()
            v_cat = v_cat[:, :, -self.window_size :, :].contiguous()

        scores = torch.matmul(q, k_cat.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_cat).squeeze(2).contiguous().view(bsz, self.d_model)
        return self.out_proj(out), k_cat, v_cat


class CausalConformerBlock(nn.Module):
    """Macaron-style Conformer block with causal attention and causal depthwise conv."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 7,
        conv_kernel: int = 9,
        attn_window: int = 96,
        ffn_expansion: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        d_ff = d_model * ffn_expansion

        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = CausalLocalAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_size=attn_window,
            dropout=dropout,
        )
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Linear(d_model, 2 * d_model)
        self.conv_dw = CausalDepthwiseConv1d(d_model, kernel_size=conv_kernel)
        self.conv_post_norm = nn.LayerNorm(d_model)
        self.conv_pw2 = nn.Linear(d_model, d_model)
        self.conv_drop = nn.Dropout(dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        x = x + self.attn_drop(self.attn(self.attn_norm(x)))

        c = self.conv_pw1(self.conv_norm(x))
        c = F.glu(c, dim=-1)
        c = self.conv_dw(c)
        c = F.silu(self.conv_post_norm(c))
        c = self.conv_drop(self.conv_pw2(c))
        x = x + c

        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)

    def step(
        self,
        x_t: torch.Tensor,
        conv_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-frame causal forward pass matching `forward()` exactly."""
        x = x_t + 0.5 * self.ffn1(self.ffn1_norm(x_t))
        a_out, k_new, v_new = self.attn.step(self.attn_norm(x), k_cache, v_cache)
        x = x + a_out

        c = self.conv_pw1(self.conv_norm(x))
        c = F.glu(c, dim=-1)
        c, conv_new = self.conv_dw.step(c, conv_cache)
        c = F.silu(self.conv_post_norm(c))
        c = self.conv_pw2(c)
        x = x + c

        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x), conv_new, k_new, v_new


@dataclass
class ConformerStreamState:
    """Rolling causal caches for frame-by-frame streaming inference."""

    conv_caches: list[torch.Tensor]
    k_caches: list[torch.Tensor]
    v_caches: list[torch.Tensor]


class CausalMotionConformer(nn.Module):
    """Compact streaming Causal Conformer (~5.5M params) with 4 multi-task heads."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        d_model: int = 224,
        n_layers: int = 6,
        n_heads: int = 7,
        conv_kernel: int = 9,
        attn_window: int = 96,
        ffn_expansion: int = 3,
        dropout: float = 0.1,
        num_ctc_classes: int = NUM_CTC_CLASSES,
        num_finger_classes: int = NUM_FINGERS,
        num_key_classes: int = NUM_KEY_CLASSES,
    ) -> None:
        super().__init__()
        self.config: dict[str, Any] = {
            "input_dim": input_dim,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "conv_kernel": conv_kernel,
            "attn_window": attn_window,
            "ffn_expansion": ffn_expansion,
            "dropout": dropout,
            "num_ctc_classes": num_ctc_classes,
            "num_finger_classes": num_finger_classes,
            "num_key_classes": num_key_classes,
        }
        self.input_dim = int(input_dim)
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_pad = conv_kernel - 1

        # Linear projection BEFORE LayerNorm so no single input channel can rescale others.
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                CausalConformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    conv_kernel=conv_kernel,
                    attn_window=attn_window,
                    ffn_expansion=ffn_expansion,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.ctc_head = nn.Linear(d_model, num_ctc_classes)
        self.tap_head = nn.Linear(d_model, 1)
        self.finger_tap_head = nn.Linear(d_model, num_finger_classes)
        self.finger_head = nn.Linear(d_model, num_finger_classes)
        self.key_head = nn.Linear(d_model, num_key_classes)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_state(
        self, batch_size: int = 1, device: torch.device | None = None
    ) -> ConformerStreamState:
        dev = device or next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        conv_caches = [
            torch.zeros(batch_size, self.d_model, self.conv_pad, device=dev, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        k_caches = [
            torch.zeros(batch_size, self.n_heads, 0, self.head_dim, device=dev, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        v_caches = [
            torch.zeros(batch_size, self.n_heads, 0, self.head_dim, device=dev, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        return ConformerStreamState(conv_caches=conv_caches, k_caches=k_caches, v_caches=v_caches)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Batch forward pass on `(B, T, input_dim)`."""
        h = self.in_proj(features)
        for blk in self.blocks:
            h = blk(h)
        return {
            "ctc_logits": self.ctc_head(h),  # (B, T, 35)
            "tap_logits": self.tap_head(h).squeeze(-1),  # (B, T)
            "finger_tap_logits": self.finger_tap_head(h),  # (B, T, 10)
            "finger_logits": self.finger_head(h),  # (B, T, 10)
            "key_logits": self.key_head(h),  # (B, T, 34)
        }

    def step(
        self,
        feat_t: torch.Tensor,
        state: ConformerStreamState,
    ) -> tuple[dict[str, torch.Tensor], ConformerStreamState]:
        """Strictly causal single-frame step on `(B, input_dim)`."""
        h = self.in_proj(feat_t)
        new_conv: list[torch.Tensor] = []
        new_k: list[torch.Tensor] = []
        new_v: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            h, c_i, k_i, v_i = blk.step(
                h, state.conv_caches[i], state.k_caches[i], state.v_caches[i]
            )
            new_conv.append(c_i)
            new_k.append(k_i)
            new_v.append(v_i)
        outputs = {
            "ctc_logits": self.ctc_head(h),
            "tap_logits": self.tap_head(h).squeeze(-1),
            "finger_tap_logits": self.finger_tap_head(h),
            "finger_logits": self.finger_head(h),
            "key_logits": self.key_head(h),
        }
        return outputs, ConformerStreamState(conv_caches=new_conv, k_caches=new_k, v_caches=new_v)


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    tap_pos_weight: float = 2.0,
    ftap_pos_weight: float = 3.0,
    key_label_smoothing: float = 0.15,
    w_ctc: float = 1.0,
    w_tap: float = 1.0,
    w_ftap: float = 2.0,
    w_finger: float = 1.25,
    w_key: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint CTC + weighted tap BCE + finger CE + keystroke CE loss."""
    feat_lens = batch["lengths"]
    tap_targets = batch["tap_targets"]
    finger_targets = batch["finger_targets"]
    key_targets = batch["key_targets"]
    ctc_targets = batch["ctc_targets"]
    ctc_target_lens = batch["ctc_lengths"]

    bsz, max_t = tap_targets.shape
    device = tap_targets.device
    frame_mask = torch.arange(max_t, device=device).unsqueeze(0) < feat_lens.unsqueeze(1)

    # 1. CTC loss (computed in float32 for numerical stability under bf16 autocast)
    ctc_loss = torch.zeros((), device=device, dtype=torch.float32)
    valid_ctc = ctc_target_lens > 0
    if bool(valid_ctc.any()):
        log_probs = F.log_softmax(outputs["ctc_logits"][valid_ctc].float(), dim=-1).transpose(0, 1)
        in_lens = feat_lens[valid_ctc]
        tgt_lens = ctc_target_lens[valid_ctc]
        if ctc_targets.dim() == 1:
            # Already flat concatenated targets matching ctc_target_lens > 0
            flat_targets = ctc_targets
        else:
            rows = [
                ctc_targets[idx, : int(ctc_target_lens[idx].item())]
                for idx in torch.nonzero(valid_ctc, as_tuple=False).squeeze(-1).tolist()
            ]
            flat_targets = torch.cat(rows, dim=0)
        ctc_loss = F.ctc_loss(
            log_probs,
            flat_targets,
            in_lens,
            tgt_lens,
            blank=0,
            reduction="mean",
            zero_infinity=True,
        )

    # 2. Tap peak detection loss (weighted BCE over valid frames)
    pos_w = torch.tensor(tap_pos_weight, device=device, dtype=torch.float32)
    tap_bce = F.binary_cross_entropy_with_logits(
        outputs["tap_logits"].float(),
        tap_targets.float(),
        pos_weight=pos_w,
        reduction="none",
    )
    tap_loss = (tap_bce * frame_mask.float()).sum() / frame_mask.float().sum().clamp(min=1.0)

    # 3. 10-finger classification CE (only near tap peaks; ignore_index=-100)
    f_flat = outputs["finger_logits"].float().reshape(-1, outputs["finger_logits"].shape[-1])
    ft_flat = finger_targets.reshape(-1)
    if bool((ft_flat != -100).any()):
        finger_loss = F.cross_entropy(f_flat, ft_flat, ignore_index=-100)
    else:
        finger_loss = torch.zeros((), device=device, dtype=torch.float32)

    # 2b. Per-finger 10-channel tap peak detection loss (no cross-finger suppression)
    ftap_loss = torch.zeros((), device=device, dtype=torch.float32)
    if "per_finger_tap_targets" in batch and "finger_tap_logits" in outputs:
        ft_pos_w = torch.tensor(ftap_pos_weight, device=device, dtype=torch.float32)
        ftap_bce = F.binary_cross_entropy_with_logits(
            outputs["finger_tap_logits"].float(),
            batch["per_finger_tap_targets"].float(),
            pos_weight=ft_pos_w,
            reduction="none",
        )
        m3 = frame_mask.unsqueeze(-1).float()
        ftap_loss = (ftap_bce * m3).sum() / (m3.sum() * float(ftap_bce.shape[-1])).clamp(min=1.0)

    # 4. Stroke character classification CE with label smoothing for cross-donor calibration
    k_flat = outputs["key_logits"].float().reshape(-1, outputs["key_logits"].shape[-1])
    kt_flat = key_targets.reshape(-1)
    if bool((kt_flat != -100).any()):
        key_loss = F.cross_entropy(
            k_flat,
            kt_flat,
            ignore_index=-100,
            label_smoothing=float(key_label_smoothing),
        )
    else:
        key_loss = torch.zeros((), device=device, dtype=torch.float32)

    total = (
        w_ctc * ctc_loss
        + w_tap * tap_loss
        + w_ftap * ftap_loss
        + w_finger * finger_loss
        + w_key * key_loss
    )
    metrics = {
        "loss": float(total.detach().item()),
        "ctc_loss": float(ctc_loss.detach().item()),
        "tap_loss": float(tap_loss.detach().item()),
        "ftap_loss": float(ftap_loss.detach().item()),
        "finger_loss": float(finger_loss.detach().item()),
        "key_loss": float(key_loss.detach().item()),
    }
    return total, metrics


def detect_per_finger_taps(
    finger_tap_probs: np.ndarray,
    finger_cls_probs: np.ndarray,
    key_logits: np.ndarray,
    *,
    threshold: float = 0.25,
    same_finger_min_gap: int = 4,
) -> list[dict[str, Any]]:
    """Detect independent per-finger tap peaks with zero cross-finger suppression.

    Args:
        finger_tap_probs: `(T, 10)` sigmoid probabilities from `finger_tap_head`.
        finger_cls_probs: `(T, 10)` softmax probabilities from `finger_head`.
        key_logits: `(T, 34)` raw logits from `key_head`.
        threshold: Per-finger peak probability threshold.
        same_finger_min_gap: Minimum frames between consecutive peaks on the *same* finger.

    Returns:
        List of dicts sorted by sub-frame quadratic peak time `t_sub`.
    """
    t_len, n_f = finger_tap_probs.shape
    events: list[dict[str, Any]] = []
    if t_len == 0:
        return events

    for f in range(n_f):
        last_t = -1000
        col = finger_tap_probs[:, f]
        for t in range(t_len):
            p_mid = float(col[t])
            if p_mid < threshold:
                continue
            p_prev = float(col[t - 1]) if t > 0 else 0.0
            p_next = float(col[t + 1]) if (t + 1) < t_len else 0.0
            if p_mid >= p_prev and p_mid > p_next and (t - last_t) >= same_finger_min_gap:
                last_t = t
                denom = max(p_prev - 2.0 * p_mid + p_next, 1e-6)
                # Quadratic vertex offset clamped to [-0.5, 0.5]
                offset = float(np.clip(0.5 * (p_prev - p_next) / denom, -0.5, 0.5))
                t_sub = float(t) + offset

                ft_row = np.clip(finger_tap_probs[t].astype(np.float32), 0.0, 1.0)
                ft_sum = float(ft_row.sum())
                ft_norm = ft_row / ft_sum if ft_sum > 1e-8 else np.full(n_f, 1.0 / n_f, np.float32)
                fc_row = finger_cls_probs[t].astype(np.float32)
                ev_fp = 0.5 * fc_row + 0.5 * ft_norm
                ev_fp = ev_fp / max(float(ev_fp.sum()), 1e-8)

                events.append(
                    {
                        "frame": int(t),
                        "t_sub": t_sub,
                        "finger_id": int(f),
                        "tap_prob": p_mid,
                        "event_finger_probs": ev_fp.astype(np.float32),
                        "finger_tap_probs": ft_row.astype(np.float32),
                        "key_logits": key_logits[t].astype(np.float32),
                    }
                )

    events.sort(key=lambda e: (e["t_sub"], e["frame"], e["finger_id"]))
    return events
