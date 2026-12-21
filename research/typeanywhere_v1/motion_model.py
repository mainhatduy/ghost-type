"""Streaming-capable CausalMotionConformer for palm-invariant motion-to-text.

Architecture (~3.1M parameters with default config):
  - Input projection: LayerNorm -> Linear(459, d_model=192) -> Dropout
  - 5 Causal Conformer blocks:
      - Half-step FFN (SwiGLU / SiLU)
      - Causal left-context Multi-Head Self-Attention (window=96 frames)
      - Causal depthwise separable 1D convolution (kernel=7)
      - Half-step FFN
  - Multi-task heads:
      - ctc_logits:    (B, T, 35)  blank + 34 VOCAB_TOKENS
      - tap_logits:    (B, T)      Gaussian peak logit
      - finger_logits: (B, T, 10)  10-finger class logits
      - key_logits:    (B, T, 34)  stroke-character logits

Batch forward and incremental single-frame `step()` share the exact same weights
and causal buffers, guaranteeing numerical parity within float32 tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.typeanywhere_v1.dataset import NUM_CTC_CLASSES, NUM_FINGERS, NUM_KEY_CLASSES
from research.typeanywhere_v1.features import FEATURE_DIM


@dataclass
class ConformerStreamState:
    """Per-block causal KV and depthwise conv buffers for single-frame streaming."""

    k_cache: list[torch.Tensor]  # each (B, n_heads, <=attn_window, head_dim)
    v_cache: list[torch.Tensor]  # each (B, n_heads, <=attn_window, head_dim)
    conv_cache: list[torch.Tensor]  # each (B, d_model, conv_kernel - 1)


class CausalConformerFFN(nn.Module):
    def __init__(self, d_model: int, expansion: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = d_model * expansion
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class CausalLocalAttention(nn.Module):
    """Multi-head causal self-attention restricted to a left window of `window` frames."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 6,
        window: int = 96,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.scale = self.head_dim**-0.5

        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        idx = torch.arange(seq_len, device=x.device)
        diff = idx[:, None] - idx[None, :]  # i - j
        allowed = (diff >= 0) & (diff < self.window)
        scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_drop(self.out_proj(out))

    def step(
        self,
        x_frame: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Process a single frame `(B, 1, D)` using rolling KV cache."""
        bsz = x_frame.shape[0]
        h = self.norm(x_frame)
        qkv = self.qkv(h).view(bsz, 1, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, 1, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        k_all = torch.cat([k_cache, k], dim=2)[:, :, -self.window :, :]
        v_all = torch.cat([v_cache, v], dim=2)[:, :, -self.window :, :]

        scores = torch.matmul(q, k_all.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_all).transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
        return self.out_proj(out), k_all, v_all


class CausalDepthwiseConvModule(nn.Module):
    """Causal Conformer convolution module with GLU gating and depthwise conv."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size - 1
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            bias=True,
        )
        self.dw_norm = nn.LayerNorm(d_model)
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.glu(self.pw_in(h), dim=-1)  # (B, T, D)
        h = h.transpose(1, 2)  # (B, D, T)
        h = F.pad(h, (self.pad, 0))
        h = self.dw_conv(h).transpose(1, 2)  # (B, T, D)
        h = F.silu(self.dw_norm(h))
        return self.drop(self.pw_out(h))

    def step(
        self,
        x_frame: torch.Tensor,
        conv_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process a single frame `(B, 1, D)` using rolling conv cache."""
        h = self.norm(x_frame)
        h = F.glu(self.pw_in(h), dim=-1).transpose(1, 2)  # (B, D, 1)
        buf = torch.cat([conv_cache, h], dim=2)  # (B, D, kernel_size)
        new_cache = buf[:, :, 1:]  # (B, D, kernel_size - 1)
        out = self.dw_conv(buf).transpose(1, 2)  # (B, 1, D)
        out = F.silu(self.dw_norm(out))
        return self.pw_out(out), new_cache


class CausalConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        attn_window: int = 96,
        conv_kernel: int = 7,
        ffn_expansion: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = CausalConformerFFN(d_model, ffn_expansion, dropout)
        self.attn = CausalLocalAttention(d_model, n_heads, attn_window, dropout)
        self.conv = CausalDepthwiseConvModule(d_model, conv_kernel, dropout)
        self.ffn2 = CausalConformerFFN(d_model, ffn_expansion, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)

    def step(
        self,
        x_frame: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        conv_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x_frame + 0.5 * self.ffn1(x_frame)
        attn_out, new_k, new_v = self.attn.step(x, k_cache, v_cache)
        x = x + attn_out
        conv_out, new_conv = self.conv.step(x, conv_cache)
        x = x + conv_out
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x), new_k, new_v, new_conv


class CausalMotionConformer(nn.Module):
    """Compact causal Conformer mapping 459-dim motion features to multi-task logits."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        d_model: int = 192,
        n_layers: int = 5,
        n_heads: int = 6,
        attn_window: int = 96,
        conv_kernel: int = 7,
        ffn_expansion: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "input_dim": input_dim,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "attn_window": attn_window,
            "conv_kernel": conv_kernel,
            "ffn_expansion": ffn_expansion,
            "dropout": dropout,
        }
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_window = attn_window
        self.conv_kernel = conv_kernel

        self.in_norm = nn.LayerNorm(input_dim)
        self.in_proj = nn.Linear(input_dim, d_model)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                CausalConformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    attn_window=attn_window,
                    conv_kernel=conv_kernel,
                    ffn_expansion=ffn_expansion,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.ctc_head = nn.Linear(d_model, NUM_CTC_CLASSES)
        self.tap_head = nn.Linear(d_model, 1)
        self.finger_head = nn.Linear(d_model, NUM_FINGERS)
        self.key_head = nn.Linear(d_model, NUM_KEY_CLASSES)

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> ConformerStreamState:
        k_cache = [
            torch.zeros((batch_size, self.n_heads, 0, self.head_dim), device=device, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        v_cache = [
            torch.zeros((batch_size, self.n_heads, 0, self.head_dim), device=device, dtype=dtype)
            for _ in range(self.n_layers)
        ]
        conv_cache = [
            torch.zeros(
                (batch_size, self.d_model, self.conv_kernel - 1),
                device=device,
                dtype=dtype,
            )
            for _ in range(self.n_layers)
        ]
        return ConformerStreamState(k_cache=k_cache, v_cache=v_cache, conv_cache=conv_cache)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run full sequence `(B, T, 459)` through causal Conformer."""
        x = self.in_drop(self.in_proj(self.in_norm(features)))
        for block in self.blocks:
            x = block(x)
        return {
            "ctc_logits": self.ctc_head(x),
            "tap_logits": self.tap_head(x).squeeze(-1),
            "finger_logits": self.finger_head(x),
            "key_logits": self.key_head(x),
        }

    def step(
        self,
        feature_frame: torch.Tensor,
        state: ConformerStreamState,
    ) -> tuple[dict[str, torch.Tensor], ConformerStreamState]:
        """Run single frame `(B, 459)` or `(B, 1, 459)` with exact causal streaming parity."""
        if feature_frame.ndim == 2:
            feature_frame = feature_frame.unsqueeze(1)
        x = self.in_proj(self.in_norm(feature_frame))
        new_k_list: list[torch.Tensor] = []
        new_v_list: list[torch.Tensor] = []
        new_c_list: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            x, nk, nv, nc = block.step(
                x,
                state.k_cache[i],
                state.v_cache[i],
                state.conv_cache[i],
            )
            new_k_list.append(nk)
            new_v_list.append(nv)
            new_c_list.append(nc)

        out = {
            "ctc_logits": self.ctc_head(x[:, 0]),
            "tap_logits": self.tap_head(x[:, 0]).squeeze(-1),
            "finger_logits": self.finger_head(x[:, 0]),
            "key_logits": self.key_head(x[:, 0]),
        }
        return out, ConformerStreamState(
            k_cache=new_k_list,
            v_cache=new_v_list,
            conv_cache=new_c_list,
        )


def compute_multitask_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    w_ctc: float = 1.0,
    w_tap: float = 2.0,
    w_finger: float = 0.75,
    w_key: float = 0.75,
    tap_pos_weight: float = 6.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint CTC + weighted tap BCE + finger CE + key CE loss."""
    ctc_logits = outputs["ctc_logits"]
    tap_logits = outputs["tap_logits"]
    finger_logits = outputs["finger_logits"]
    key_logits = outputs["key_logits"]

    lengths = batch["lengths"]
    bsz, max_t, _ = ctc_logits.shape
    mask = torch.arange(max_t, device=ctc_logits.device)[None, :] < lengths[:, None]

    # 1. CTC loss (skip if batch has zero events, e.g., pure idle)
    ctc_lengths = batch["ctc_lengths"]
    non_empty = ctc_lengths > 0
    if non_empty.any():
        log_probs = F.log_softmax(ctc_logits[non_empty].float(), dim=-1).transpose(0, 1)
        ctc_loss = F.ctc_loss(
            log_probs,
            batch["ctc_targets"],
            lengths[non_empty],
            ctc_lengths[non_empty],
            blank=0,
            reduction="mean",
            zero_infinity=True,
        )
    else:
        ctc_loss = ctc_logits.sum() * 0.0

    # 2. Weighted BCE tap peak detection loss
    tap_targets = batch["tap_targets"]
    pos_w = torch.tensor(tap_pos_weight, device=tap_logits.device, dtype=tap_logits.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        tap_logits.float(),
        tap_targets.float(),
        pos_weight=pos_w.float(),
        reduction="none",
    )
    tap_loss = (bce_raw * mask.float()).sum() / mask.float().sum().clamp_min(1.0)

    # 3. 10-finger cross-entropy near tap peaks
    finger_targets = batch["finger_targets"]
    if (finger_targets != -100).any():
        finger_loss = F.cross_entropy(
            finger_logits.reshape(-1, NUM_FINGERS).float(),
            finger_targets.reshape(-1),
            ignore_index=-100,
        )
    else:
        finger_loss = finger_logits.sum() * 0.0

    # 4. 34-class stroke character cross-entropy near tap peaks
    key_targets = batch["key_targets"]
    if (key_targets != -100).any():
        key_loss = F.cross_entropy(
            key_logits.reshape(-1, NUM_KEY_CLASSES).float(),
            key_targets.reshape(-1),
            ignore_index=-100,
        )
    else:
        key_loss = key_logits.sum() * 0.0

    total = w_ctc * ctc_loss + w_tap * tap_loss + w_finger * finger_loss + w_key * key_loss
    metrics = {
        "loss": float(total.detach().item()),
        "ctc": float(ctc_loss.detach().item()),
        "tap": float(tap_loss.detach().item()),
        "finger": float(finger_loss.detach().item()),
        "key": float(key_loss.detach().item()),
    }
    return total, metrics
