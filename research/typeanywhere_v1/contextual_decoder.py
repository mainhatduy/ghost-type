"""TypeAnywhere (CHI 2022) style MotionBertForTyping contextual decoder.

Uses `google/bert_uncased_L-4_H-512_A-8` backbone with token classification head
over the 33 non-backspace printable tokens in `VOCAB_TOKENS`.

Input sequence layout:
    [CLS] <WordPiece pre_text> [SEP] <tap_1 ... tap_M> [SEP]
    token_type_ids = 0 on prefix (including [CLS] and first [SEP]), 1 on taps + final [SEP].

At each tap position k:
    input_emb = word_embed([MASK]) + finger_adapter(finger_probs[k]) + key_adapter(log_key_probs[k])
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, BertConfig, BertModel

from research.typeanywhere_v1.dataset import (
    NUM_FINGERS,
    NUM_PRINTABLE_CLASSES,
    PRINTABLE_TOKENS,
)

DEFAULT_BERT_NAME = "google/bert_uncased_L-4_H-512_A-8"
UNIFORM_KEY_PROB = 1.0 / NUM_PRINTABLE_CLASSES
UNIFORM_LOG_KEY_PROB = math.log(UNIFORM_KEY_PROB)


def printable_idx_to_char(idx: int) -> str:
    tok = PRINTABLE_TOKENS[idx]
    return " " if tok == "space" else tok


class MotionBertForTyping(nn.Module):
    """BERT token-classification contextual decoder conditioned on finger & key priors."""

    def __init__(
        self,
        pretrained_name: str = DEFAULT_BERT_NAME,
        *,
        bert_config: BertConfig | None = None,
        num_fingers: int = NUM_FINGERS,
        num_keys: int = NUM_PRINTABLE_CLASSES,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pretrained_name = pretrained_name
        self.num_fingers = num_fingers
        self.num_keys = num_keys

        if bert_config is not None:
            self.bert = BertModel(bert_config, add_pooling_layer=False)
            hidden_size = bert_config.hidden_size
            self.mask_token_id = 103 if bert_config.vocab_size > 103 else 0
            self.cls_token_id = 101 if bert_config.vocab_size > 101 else 0
            self.sep_token_id = 102 if bert_config.vocab_size > 102 else 0
        else:
            try:
                self.bert = BertModel.from_pretrained(pretrained_name, add_pooling_layer=False)
            except Exception as exc:
                if "weights_only" not in str(exc) and "zipfile" not in str(exc):
                    raise
                # Legacy Google BERT checkpoints ship pre-1.6 pytorch_model.bin files.
                from huggingface_hub import hf_hub_download

                cfg = BertConfig.from_pretrained(pretrained_name)
                self.bert = BertModel(cfg, add_pooling_layer=False)
                bin_path = hf_hub_download(repo_id=pretrained_name, filename="pytorch_model.bin")
                raw_sd = torch.load(bin_path, map_location="cpu", weights_only=False)
                stripped_sd = {
                    k[5:] if k.startswith("bert.") else k: v
                    for k, v in raw_sd.items()
                    if k.startswith("bert.") or k in self.bert.state_dict()
                }
                self.bert.load_state_dict(stripped_sd, strict=False)
            hidden_size = self.bert.config.hidden_size
            self.mask_token_id = 103
            self.cls_token_id = 101
            self.sep_token_id = 102

        self.hidden_size = hidden_size
        self.finger_adapter = nn.Sequential(
            nn.Linear(num_fingers, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.key_adapter = nn.Sequential(
            nn.Linear(num_keys, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_keys)

    def forward(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        finger_probs: torch.Tensor,
        log_key_probs: torch.Tensor,
        tap_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits `(B, M, 33)` for the `M` tap positions.

        Args:
            prefix_ids: `(B, P)` token IDs for `[CLS] <pre_text> [SEP]`.
            prefix_mask: `(B, P)` attention mask (1=valid, 0=pad).
            finger_probs: `(B, M, 10)` finger probability distributions per tap.
            log_key_probs: `(B, M, 33)` log key probability distributions per tap.
            tap_mask: `(B, M)` attention mask (1=valid tap, 0=pad).
        """
        bsz, p_len = prefix_ids.shape
        m_len = finger_probs.shape[1]
        device = prefix_ids.device

        word_emb = self.bert.embeddings.word_embeddings

        # Prefix embeddings + token_type_ids=0
        prefix_emb = word_emb(prefix_ids)
        prefix_tt = torch.zeros((bsz, p_len), dtype=torch.long, device=device)

        # Tap embeddings: word_embed([MASK]) + finger_adapter + key_adapter
        mask_ids = torch.full((bsz, m_len), self.mask_token_id, dtype=torch.long, device=device)
        tap_emb = (
            word_emb(mask_ids) + self.finger_adapter(finger_probs) + self.key_adapter(log_key_probs)
        )
        tap_tt = torch.ones((bsz, m_len), dtype=torch.long, device=device)

        # Final [SEP] token
        sep_ids = torch.full((bsz, 1), self.sep_token_id, dtype=torch.long, device=device)
        sep_emb = word_emb(sep_ids)
        sep_tt = torch.ones((bsz, 1), dtype=torch.long, device=device)
        sep_mask = torch.ones((bsz, 1), dtype=prefix_mask.dtype, device=device)

        inputs_embeds = torch.cat([prefix_emb, tap_emb, sep_emb], dim=1)
        token_type_ids = torch.cat([prefix_tt, tap_tt, sep_tt], dim=1)
        attention_mask = torch.cat([prefix_mask, tap_mask, sep_mask], dim=1)

        hidden = self.bert(
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        tap_hidden = hidden[:, p_len : p_len + m_len, :]
        return self.classifier(self.dropout(tap_hidden))

    @torch.no_grad()
    def decode_candidates(
        self,
        prefix_ids: list[int],
        finger_probs: np.ndarray,
        key_probs: np.ndarray | None = None,
        *,
        top_k: int = 3,
        use_key_prior: bool = True,
        device: torch.device | str | None = None,
    ) -> list[str]:
        """Generate top-K candidate strings including adjacent-tap transpositions.

        Follows TypeAnywhere CHI 2022 Section 4.6: score the original tap order and
        adjacent-pair swaps, returning up to `top_k` unique candidates.
        """
        m_len = int(finger_probs.shape[0])
        if m_len == 0:
            return []
        dev = device or next(self.parameters()).device

        if key_probs is not None and use_key_prior:
            kp = np.clip(key_probs.astype(np.float32), 1e-6, 1.0)
            kp = kp / kp.sum(axis=-1, keepdims=True)
            log_kp = np.log(kp)
        else:
            log_kp = np.full((m_len, self.num_keys), UNIFORM_LOG_KEY_PROB, dtype=np.float32)

        fp = finger_probs.astype(np.float32)

        # Cap prefix length to fit BERT max_position_embeddings (512)
        max_pos = getattr(self.bert.config, "max_position_embeddings", 512)
        max_prefix = max(2, max_pos - m_len - 2)
        if len(prefix_ids) > max_prefix:
            prefix_ids = [prefix_ids[0], *prefix_ids[-(max_prefix - 1) :]]

        orders: list[list[int]] = [list(range(m_len))]
        # Add adjacent-tap transposition candidates near the end of the buffer (<=12 swaps)
        start_swap = max(0, m_len - 12)
        for i in range(start_swap, m_len - 1):
            swapped = list(range(m_len))
            swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
            orders.append(swapped)

        n_cand = len(orders)
        p_t = torch.tensor(prefix_ids, dtype=torch.long, device=dev).unsqueeze(0).expand(n_cand, -1)
        p_mask = torch.ones_like(p_t)
        fp_batch = np.stack([fp[o] for o in orders], axis=0)
        lkp_batch = np.stack([log_kp[o] for o in orders], axis=0)
        fp_t = torch.from_numpy(fp_batch).to(dev)
        lkp_t = torch.from_numpy(lkp_batch).to(dev)
        tap_mask = torch.ones((n_cand, m_len), dtype=torch.long, device=dev)

        logits = self.forward(p_t, p_mask, fp_t, lkp_t, tap_mask)  # (N, M, 33)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        # Score each ordering by sum of max log-probs
        best_lp, best_ids = log_probs.max(dim=-1)  # (N, M)
        scores = best_lp.sum(dim=-1).cpu().numpy()
        best_ids_np = best_ids.cpu().numpy()

        ranked: list[tuple[float, str]] = []
        seen: set[str] = set()
        for ci in np.argsort(-scores):
            text = "".join(printable_idx_to_char(int(k)) for k in best_ids_np[ci])
            if text not in seen:
                seen.add(text)
                ranked.append((float(scores[ci]), text))

        # Also add top-2 alternative character variants at the lowest-confidence position
        if len(ranked) < top_k and m_len > 0:
            orig_lp = log_probs[0]  # (M, 33)
            top2_val, top2_idx = orig_lp.topk(2, dim=-1)
            margins = (top2_val[:, 0] - top2_val[:, 1]).cpu().numpy()
            top2_idx_np = top2_idx.cpu().numpy()
            orig_score = float(scores[0])
            for pos in np.argsort(margins)[:4]:
                alt_chars = list(ranked[0][1])
                alt_chars[int(pos)] = printable_idx_to_char(int(top2_idx_np[pos, 1]))
                alt_text = "".join(alt_chars)
                if alt_text not in seen:
                    seen.add(alt_text)
                    ranked.append((orig_score - float(margins[pos]), alt_text))
                if len(ranked) >= top_k:
                    break

        ranked.sort(key=lambda x: -x[0])
        return [text for _, text in ranked[:top_k]]


def build_prefix_ids(
    tokenizer: Any | None,
    pre_text: str,
    *,
    cls_token_id: int = 101,
    sep_token_id: int = 102,
    max_prefix_tokens: int = 64,
) -> list[int]:
    """Encode `pre_text` into `[CLS] <WordPiece pre_text> [SEP]`."""
    pre_text = pre_text.strip()
    if not pre_text or tokenizer is None:
        return [cls_token_id, sep_token_id]
    ids = tokenizer.encode(
        pre_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max(1, max_prefix_tokens - 2),
    )
    return [cls_token_id, *ids, sep_token_id]


def load_bert_tokenizer(name_or_path: str = DEFAULT_BERT_NAME) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(name_or_path)
