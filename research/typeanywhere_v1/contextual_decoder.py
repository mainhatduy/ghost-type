"""TypeAnywhere (CHI 2022) MotionBertForTyping contextual decoder + top-K search."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, BertConfig, BertModel

from research.sim_v1.keyboard import VirtualKeyboard
from research.sim_v1.persona import plan_keystrokes, sample_persona
from research.typeanywhere_v1.dataset import (
    NUM_FINGERS,
    NUM_PRINTABLE_CLASSES,
    PRINTABLE_TOKENS,
    TOKEN_TO_PRINTABLE_IDX,
)

DEFAULT_BERT_NAME = "google/bert_uncased_L-4_H-512_A-8"
UNIFORM_KEY_PROB = 1.0 / NUM_PRINTABLE_CLASSES
UNIFORM_LOG_KEY_PROB = math.log(UNIFORM_KEY_PROB)

# Common non-thumb spacebar fingers (e.g., index/middle for hunt-and-peck / non-touch typists)
NON_THUMB_SPACE_FINGERS: tuple[int, ...] = (1, 2, 3, 6, 7)


def _token_to_char(tok: str) -> str:
    return " " if tok == "space" else tok


def _char_to_token(ch: str) -> str | None:
    if ch == " ":
        return "space"
    return ch if ch in TOKEN_TO_PRINTABLE_IDX else None


def _probs_to_text(indices: list[int] | np.ndarray) -> str:
    return "".join(_token_to_char(PRINTABLE_TOKENS[int(i)]) for i in indices)


class MotionBertForTyping(nn.Module):
    """BertForTokenClassification-style decoder with explicit `key_gate` adapter.

    Input layout:
      `[CLS] <WordPiece pre_text> [SEP] <tap_1 ... tap_M> [SEP]`
    with `token_type_ids = 0` on prefix and `1` on tap positions.
    At each tap position `k`:
      `embed = word_embed([MASK]) + finger_adapter(finger_probs[k])`
      `      + key_gate * key_adapter(clamp(log_key_probs[k] - mean, -6, 6))`
    """

    def __init__(
        self,
        pretrained_name: str | None = DEFAULT_BERT_NAME,
        *,
        bert_config: BertConfig | None = None,
        num_fingers: int = NUM_FINGERS,
        num_classes: int = NUM_PRINTABLE_CLASSES,
        cls_token_id: int = 101,
        sep_token_id: int = 102,
        mask_token_id: int = 103,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if bert_config is not None:
            self.bert = BertModel(bert_config, add_pooling_layer=False)
            self.pretrained_name = pretrained_name or "custom"
        elif pretrained_name is not None:
            try:
                self.bert = BertModel.from_pretrained(
                    pretrained_name,
                    add_pooling_layer=False,
                    use_safetensors=True,
                )
            except Exception:
                # Google BERT-small ships a pre-1.6 .bin; refs/pr/5 or PyTorch legacy load works.
                try:
                    self.bert = BertModel.from_pretrained(
                        pretrained_name,
                        add_pooling_layer=False,
                        revision="refs/pr/5",
                    )
                except Exception:
                    import os

                    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
                    self.bert = BertModel.from_pretrained(
                        pretrained_name,
                        add_pooling_layer=False,
                    )
            self.pretrained_name = pretrained_name
        else:
            raise ValueError("Provide either pretrained_name or bert_config")

        hidden = self.bert.config.hidden_size
        self.hidden_size = hidden
        self.num_fingers = num_fingers
        self.num_classes = num_classes
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.mask_token_id = mask_token_id

        self.finger_adapter = nn.Sequential(
            nn.Linear(num_fingers, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.key_adapter = nn.Sequential(
            nn.Linear(num_classes, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_classes)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        finger_probs: torch.Tensor,
        log_key_probs: torch.Tensor,
        tap_mask: torch.Tensor,
        key_gate: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Forward pass returning tap-position logits `(B, M, num_classes)`.

        Args:
            prefix_ids: `(B, P)` token IDs starting with `[CLS]` and ending with `[SEP]`.
            prefix_mask: `(B, P)` 1 for valid prefix tokens, 0 for pad.
            finger_probs: `(B, M, 10)` probability vector per tap.
            log_key_probs: `(B, M, 33)` log-probabilities per tap.
            tap_mask: `(B, M)` 1 for valid taps, 0 for pad.
            key_gate: Optional `(B, 1, 1)` or scalar float in `[0.0, 1.0]` gating `key_adapter`.
                Defaults to `1.0`. Pass `0.0` for pure TypeAnywhere finger-ID decoding.
        """
        bsz, p_len = prefix_ids.shape
        m_len = finger_probs.shape[1]
        device = prefix_ids.device

        word_emb = self.bert.embeddings.word_embeddings
        prefix_emb = word_emb(prefix_ids)  # (B, P, H)

        # Build gated tap embeddings: [MASK] + finger_adapter + key_gate * key_adapter(centered_lkp)
        mask_ids = torch.full((bsz, m_len), self.mask_token_id, dtype=torch.long, device=device)
        mask_emb = word_emb(mask_ids)
        f_emb = self.finger_adapter(finger_probs.to(prefix_emb.dtype))

        centered_lkp = torch.clamp(
            log_key_probs - log_key_probs.mean(dim=-1, keepdim=True),
            min=-6.0,
            max=6.0,
        )
        k_emb = self.key_adapter(centered_lkp.to(prefix_emb.dtype))
        if key_gate is not None:
            if isinstance(key_gate, (float, int)):
                gate = float(key_gate)
            else:
                gate = key_gate.to(prefix_emb.dtype).view(bsz, 1, 1)
            k_emb = gate * k_emb

        tap_emb = mask_emb + f_emb + k_emb

        sep_ids = torch.full((bsz, 1), self.sep_token_id, dtype=torch.long, device=device)
        sep_emb = word_emb(sep_ids)

        inputs_embeds = torch.cat([prefix_emb, tap_emb, sep_emb], dim=1)  # (B, P+M+1, H)
        total_len = p_len + m_len + 1

        # token_type_ids: 0 on prefix, 1 on taps and trailing [SEP]
        token_type_ids = torch.zeros((bsz, total_len), dtype=torch.long, device=device)
        token_type_ids[:, p_len:] = 1

        # position_ids: sequential 0..total_len-1
        position_ids = torch.arange(total_len, dtype=torch.long, device=device).unsqueeze(0)
        position_ids = position_ids.expand(bsz, -1)

        sep_mask = torch.ones((bsz, 1), dtype=prefix_mask.dtype, device=device)
        attn_mask = torch.cat([prefix_mask, tap_mask, sep_mask], dim=1)  # (B, P+M+1)

        enc_out = self.bert(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
        )
        seq_out = enc_out.last_hidden_state

        tap_out = seq_out[:, p_len : p_len + m_len, :]
        return self.classifier(self.dropout(tap_out))

    @torch.no_grad()
    def decode_candidates(
        self,
        prefix_ids: list[int] | torch.Tensor,
        finger_probs: np.ndarray,
        key_probs: np.ndarray | None = None,
        *,
        top_k: int = 3,
        use_key_prior: bool = True,
        prior_alpha: float = 0.20,
        device: torch.device | None = None,
    ) -> list[str]:
        """Decode top-K candidate strings including adjacent-tap transpositions (CHI 2022 §4.6)."""
        if finger_probs.shape[0] == 0:
            return []
        dev = device or next(self.parameters()).device
        was_training = self.training
        self.eval()

        if isinstance(prefix_ids, list):
            p_t = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        else:
            p_t = prefix_ids.to(dev)
            if p_t.dim() == 1:
                p_t = p_t.unsqueeze(0)
        p_mask = torch.ones_like(p_t)

        m_len = int(finger_probs.shape[0])
        fp_t = torch.from_numpy(finger_probs.astype(np.float32)).unsqueeze(0).to(dev)
        if use_key_prior and key_probs is not None:
            kp_safe = np.clip(key_probs.astype(np.float32), 1e-6, 1.0)
            kp_safe = kp_safe / kp_safe.sum(axis=-1, keepdims=True)
            lkp_t = torch.from_numpy(np.log(kp_safe)).unsqueeze(0).to(dev)
            gate: float = 1.0
        else:
            lkp_t = torch.full((1, m_len, self.num_classes), UNIFORM_LOG_KEY_PROB, device=dev)
            gate = 0.0
        t_mask = torch.ones((1, m_len), dtype=torch.long, device=dev)

        def _score_log_probs(logits_1m: torch.Tensor, lkp_1m: torch.Tensor) -> torch.Tensor:
            lp = F.log_softmax(logits_1m.float(), dim=-1)
            if use_key_prior and key_probs is not None and prior_alpha > 0.0:
                lp = F.log_softmax(lp + float(prior_alpha) * lkp_1m.float(), dim=-1)
            return lp

        logits = self.forward(p_t, p_mask, fp_t, lkp_t, t_mask, key_gate=gate)[0]
        log_probs = _score_log_probs(logits, lkp_t[0])
        top_scores, top_ids = torch.topk(log_probs, k=min(3, self.num_classes), dim=-1)

        base_ids = top_ids[:, 0].cpu().tolist()
        base_score = float(top_scores[:, 0].sum().item())
        scored: dict[str, float] = {_probs_to_text(base_ids): base_score}

        # Single-position second/third-best substitutions
        for pos in range(m_len):
            for alt_rank in (1, 2):
                if alt_rank >= top_ids.shape[1]:
                    continue
                alt_ids = list(base_ids)
                alt_ids[pos] = int(top_ids[pos, alt_rank].item())
                delta = float((top_scores[pos, alt_rank] - top_scores[pos, 0]).item())
                cand = _probs_to_text(alt_ids)
                if cand not in scored or (base_score + delta) > scored[cand]:
                    scored[cand] = base_score + delta

        # Adjacent-tap transpositions (CHI 2022 §4.6) when two taps are close in order
        if m_len >= 2 and top_k > 1:
            # Select up to 4 most uncertain adjacent pairs to keep latency low
            margins = (top_scores[:, 0] - top_scores[:, 1]).cpu().numpy()
            pair_scores = [
                (float(margins[i] + margins[i + 1]), i)
                for i in range(m_len - 1)
                if int(fp_t[0, i].argmax()) != int(fp_t[0, i + 1].argmax())
            ]
            pair_scores.sort(key=lambda x: x[0])
            for _, i in pair_scores[:4]:
                fp_swap = fp_t.clone()
                fp_swap[0, i], fp_swap[0, i + 1] = fp_t[0, i + 1].clone(), fp_t[0, i].clone()
                lkp_swap = lkp_t.clone()
                lkp_swap[0, i], lkp_swap[0, i + 1] = lkp_t[0, i + 1].clone(), lkp_t[0, i].clone()
                logits_s = self.forward(p_t, p_mask, fp_swap, lkp_swap, t_mask, key_gate=gate)[0]
                lp_s = _score_log_probs(logits_s, lkp_swap[0])
                s_vals, s_ids = lp_s.max(dim=-1)
                cand = _probs_to_text(s_ids.cpu().tolist())
                score_val = float(s_vals.sum().item()) - 0.15  # tiny swap penalty
                if cand not in scored or score_val > scored[cand]:
                    scored[cand] = score_val

        if was_training:
            self.train()

        ordered = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        return [c for c, _ in ordered[:top_k]]


def load_bert_tokenizer(pretrained_name: str = DEFAULT_BERT_NAME) -> Any:
    return AutoTokenizer.from_pretrained(pretrained_name)


def build_prefix_ids(
    tokenizer: Any | None,
    pre_text: str,
    *,
    cls_token_id: int = 101,
    sep_token_id: int = 102,
    max_prefix_tokens: int = 24,
) -> list[int]:
    """Tokenize `pre_text` into `[CLS] <WordPiece...> [SEP]`."""
    if tokenizer is None or not pre_text.strip():
        return [cls_token_id, sep_token_id]
    ids = tokenizer.encode(pre_text.strip().lower(), add_special_tokens=False)
    if len(ids) > max_prefix_tokens - 2:
        ids = ids[-(max_prefix_tokens - 2) :]
    return [cls_token_id, *ids, sep_token_id]


def _make_key_neighbors() -> dict[int, list[int]]:
    """Precompute spatial QWERTY neighbor token indices for realistic noisy key priors."""
    rows = [
        "qwertyuiop",
        "asdfghjkl",
        "zxcvbnm.,'",
    ]
    coords: dict[str, tuple[float, float]] = {}
    for r, row in enumerate(rows):
        off = r * 0.5
        for c, ch in enumerate(row):
            coords[ch] = (c + off, float(r))
    coords[" "] = (4.5, 3.0)
    coords["-"] = (10.5, 0.0)
    coords["?"] = (10.5, 2.0)

    neighbors: dict[int, list[int]] = {}
    for tok, idx in TOKEN_TO_PRINTABLE_IDX.items():
        ch = _token_to_char(tok)
        pos = coords.get(ch)
        if pos is None:
            neighbors[idx] = [idx]
            continue
        dists = []
        for other_tok, other_idx in TOKEN_TO_PRINTABLE_IDX.items():
            if other_idx == idx:
                continue
            op = coords.get(_token_to_char(other_tok))
            if op is None:
                continue
            d = math.hypot(pos[0] - op[0], pos[1] - op[1])
            if d <= 1.85:
                dists.append((d, other_idx))
        dists.sort()
        neighbors[idx] = [idx] + [oi for _, oi in dists[:6]]
    return neighbors


_KEY_NEIGHBORS = _make_key_neighbors()


def _make_finger_map_for_style(style_bucket: str, rng: random.Random) -> dict[str, int]:
    """Create a character -> finger_id map for any 10/8/6/4/2-finger TypingPersona."""
    np_rng = np.random.default_rng(rng.randint(0, 10_000_000))
    bucket = style_bucket.replace("_", "-")
    persona = sample_persona(
        persona_id=f"lm_{bucket}",
        rng=np_rng,
        style_bucket=bucket,
    )
    object.__setattr__(persona, "typo_prob", 0.0)
    kb = VirtualKeyboard(persona.keyboard_transform)
    fmap: dict[str, int] = {}
    for tok in PRINTABLE_TOKENS:
        ch = _token_to_char(tok)
        try:
            plan = plan_keystrokes(persona, kb, ch, np_rng)
            fmap[ch] = int(plan[0].finger_id) if plan else (5 if ch == " " else 3)
        except Exception:
            fmap[ch] = 5 if ch == " " else (9 if ch in ".,'?" else 3)
    return fmap


class TypingLMDataset(Dataset):
    """Dataset of `(pre_text, target_phrase)` mapped across 5 typing styles + gated key noise.

    Includes non-thumb spacebar masks (for donors/typists using index/middle for space),
    `key_gate = 0.0` pure-finger dropout (`key_dropout_prob = 0.50`), and temperature-smoothed
    key priors (`T in [0.5, 1.8]`) when `key_gate = 1.0`.
    """

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        tokenizer: Any | None = None,
        *,
        styles: tuple[str, ...] = ("10_finger", "8_finger", "6_finger", "4_finger", "2_finger"),
        key_dropout_prob: float = 0.50,
        finger_noise_prob: float = 0.08,
        non_thumb_space_prob: float = 0.20,
        max_prefix_tokens: int = 24,
        max_target_chars: int = 40,
        seed: int = 42,
    ) -> None:
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.styles = styles
        self.key_dropout_prob = float(key_dropout_prob)
        self.finger_noise_prob = float(finger_noise_prob)
        self.non_thumb_space_prob = float(non_thumb_space_prob)
        self.max_prefix_tokens = max_prefix_tokens
        self.max_target_chars = max_target_chars
        self.base_seed = seed

        rng = random.Random(seed)
        self.style_maps = {s: _make_finger_map_for_style(s, rng) for s in styles}
        self._prefix_cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.pairs)

    def _get_prefix_ids(self, pre_text: str) -> list[int]:
        if pre_text not in self._prefix_cache:
            self._prefix_cache[pre_text] = build_prefix_ids(
                self.tokenizer,
                pre_text,
                max_prefix_tokens=self.max_prefix_tokens,
            )
        return self._prefix_cache[pre_text]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(self.base_seed + idx * 1009)
        pre_text, target = self.pairs[idx]
        target = target[: self.max_target_chars]
        style = rng.choice(self.styles)
        fmap = self.style_maps[style]
        # Occasionally reassign spacebar to a non-thumb finger (index/middle)
        space_override = (
            rng.choice(NON_THUMB_SPACE_FINGERS)
            if rng.random() < self.non_thumb_space_prob
            else None
        )

        # Keep clean printable chars
        chars = [ch for ch in target if _char_to_token(ch) is not None]
        if not chars:
            chars = ["a"]

        m_len = len(chars)
        finger_probs = np.zeros((m_len, NUM_FINGERS), dtype=np.float32)
        key_probs = np.zeros((m_len, NUM_PRINTABLE_CLASSES), dtype=np.float32)
        target_ids = np.zeros(m_len, dtype=np.int64)

        use_key = rng.random() >= self.key_dropout_prob
        key_gate = 1.0 if use_key else 0.0
        temp = rng.uniform(0.5, 1.8)

        for k, ch in enumerate(chars):
            tok = _char_to_token(ch)
            assert tok is not None
            tid = TOKEN_TO_PRINTABLE_IDX[tok]
            target_ids[k] = tid

            fid = space_override if (ch == " " and space_override is not None) else fmap.get(ch, 5)
            # Soft realistic finger distribution (occasional adjacent-finger confusion)
            if rng.random() < self.finger_noise_prob:
                fid_obs = int(np.clip(fid + rng.choice([-1, 1]), 0, NUM_FINGERS - 1))
            else:
                fid_obs = fid
            fp = np.full(NUM_FINGERS, 0.015, dtype=np.float32)
            fp[fid_obs] += 0.85
            if fid_obs > 0:
                fp[fid_obs - 1] += 0.04
            if fid_obs < NUM_FINGERS - 1:
                fp[fid_obs + 1] += 0.04
            finger_probs[k] = fp / fp.sum()

            if use_key:
                # Temperature-smoothed noisy key distribution over spatial QWERTY neighbors
                nbrs = _KEY_NEIGHBORS.get(tid, [tid])
                logits_k = np.full(NUM_PRINTABLE_CLASSES, -4.5, dtype=np.float32)
                if rng.random() < 0.72:
                    logits_k[tid] = rng.uniform(1.0, 3.0)
                    for nb in nbrs[1:]:
                        logits_k[nb] = rng.uniform(-1.5, 1.2)
                else:
                    # Simulate Conformer confusion placing mass on a neighbor
                    chosen = rng.choice(nbrs)
                    logits_k[chosen] = rng.uniform(0.8, 2.5)
                    logits_k[tid] = rng.uniform(0.0, 1.8)
                    for nb in nbrs[1:]:
                        if nb != chosen:
                            logits_k[nb] = rng.uniform(-1.5, 0.8)
                logits_k = logits_k / temp
                logits_k -= logits_k.max()
                ek = np.exp(logits_k)
                key_probs[k] = ek / ek.sum()
            else:
                key_probs[k] = UNIFORM_KEY_PROB

        return {
            "prefix_ids": self._get_prefix_ids(pre_text),
            "finger_probs": finger_probs,
            "log_key_probs": np.log(np.clip(key_probs, 1e-6, 1.0)).astype(np.float32),
            "target_ids": target_ids,
            "key_gate": np.float32(key_gate),
        }


class Stage1PosteriorDataset(Dataset):
    """Dataset of frozen Stage 1 `(finger_probs, key_probs)` at GT tap peaks for Phase 2B."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        tokenizer: Any | None = None,
        *,
        key_dropout_prob: float = 0.30,
        max_prefix_tokens: int = 24,
        seed: int = 123,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.key_dropout_prob = float(key_dropout_prob)
        self.max_prefix_tokens = max_prefix_tokens
        self.base_seed = seed
        self._prefix_cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _get_prefix_ids(self, pre_text: str) -> list[int]:
        if pre_text not in self._prefix_cache:
            self._prefix_cache[pre_text] = build_prefix_ids(
                self.tokenizer,
                pre_text,
                max_prefix_tokens=self.max_prefix_tokens,
            )
        return self._prefix_cache[pre_text]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(self.base_seed + idx * 997)
        s = self.samples[idx]
        fp = s["finger_probs"].astype(np.float32)
        kp = s["key_probs"].astype(np.float32)
        target_ids = s["target_ids"].astype(np.int64)
        pre_text = str(s.get("pre_text", ""))

        use_key = rng.random() >= self.key_dropout_prob
        if use_key:
            lkp = np.log(np.clip(kp, 1e-6, 1.0)).astype(np.float32)
            key_gate = np.float32(1.0)
        else:
            lkp = np.full_like(kp, UNIFORM_LOG_KEY_PROB, dtype=np.float32)
            key_gate = np.float32(0.0)

        return {
            "prefix_ids": self._get_prefix_ids(pre_text),
            "finger_probs": fp,
            "log_key_probs": lkp,
            "target_ids": target_ids,
            "key_gate": key_gate,
        }


def collate_typing_lm_batch(
    batch: list[dict[str, Any]],
    *,
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_p = max(len(x["prefix_ids"]) for x in batch)
    max_m = max(x["target_ids"].shape[0] for x in batch)

    prefix_ids = torch.full((bsz, max_p), pad_token_id, dtype=torch.long)
    prefix_mask = torch.zeros((bsz, max_p), dtype=torch.long)
    finger_probs = torch.zeros((bsz, max_m, NUM_FINGERS), dtype=torch.float32)
    log_key_probs = torch.full(
        (bsz, max_m, NUM_PRINTABLE_CLASSES),
        UNIFORM_LOG_KEY_PROB,
        dtype=torch.float32,
    )
    tap_mask = torch.zeros((bsz, max_m), dtype=torch.long)
    target_ids = torch.full((bsz, max_m), -100, dtype=torch.long)
    key_gate = torch.ones((bsz, 1, 1), dtype=torch.float32)

    for i, item in enumerate(batch):
        p_ids = item["prefix_ids"]
        p_len = len(p_ids)
        prefix_ids[i, :p_len] = torch.tensor(p_ids, dtype=torch.long)
        prefix_mask[i, :p_len] = 1

        m_len = item["target_ids"].shape[0]
        finger_probs[i, :m_len] = torch.from_numpy(item["finger_probs"])
        log_key_probs[i, :m_len] = torch.from_numpy(item["log_key_probs"])
        tap_mask[i, :m_len] = 1
        target_ids[i, :m_len] = torch.from_numpy(item["target_ids"])
        key_gate[i, 0, 0] = float(item.get("key_gate", 1.0))

    return {
        "prefix_ids": prefix_ids,
        "prefix_mask": prefix_mask,
        "finger_probs": finger_probs,
        "log_key_probs": log_key_probs,
        "tap_mask": tap_mask,
        "target_ids": target_ids,
        "key_gate": key_gate,
    }
