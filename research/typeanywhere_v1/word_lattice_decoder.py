"""GhostType v2.1: Spatial-Drift-Adaptive Word-Lattice + KV-Cached DistilGPT2 Beam Decoder.

Replaces unconstrained Seq2Seq generation with monotonic, drift-adaptive word-lattice decoding:
1. Clean ~30,000-word English lexicon from `wordfreq` (strictly 1-char alpha in {"a", "i"}).
2. Per-hand 2D shifted QWERTY spatial key likelihood P_shifted(c | k, delta_h).
3. Style-adaptive finger compatibility P_finger_mix(f | c) estimated from outer-finger usage.
4. Soft space lattice (high-conf splits, ambiguous split/non-split arcs, missed-space 2-word
   splits) with vectorized top-K retrieval and banded Levenshtein-Viterbi elastic DP.
5. Unsupervised per-hand 2D spatial drift self-calibration (coordinate ascent + Gaussian prior).
6. Pretrained causal `distilgpt2` beam search with KV-cache reuse + optional CTC beam rescoring.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.sim_v1.keyboard import _CANONICAL_KEY_POSITIONS, KEY_PITCH
from research.typeanywhere_v1.dataset import NUM_PRINTABLE_CLASSES, PRINTABLE_TOKENS
from research.typeanywhere_v1.word_lm_decoder import score_ctc_per_char

SPACE_IDX: int = PRINTABLE_TOKENS.index("space")
_TOKEN_TO_ID: dict[str, int] = {t: i for i, t in enumerate(PRINTABLE_TOKENS)}
_CHAR_TO_ID: dict[str, int] = {
    (" " if t == "space" else t): i for i, t in enumerate(PRINTABLE_TOKENS)
}
_PUNCT_TOKENS: tuple[str, ...] = (".", ",", "?", "!", "'")
_PUNCT_IDS: tuple[int, ...] = tuple(_TOKEN_TO_ID[t] for t in _PUNCT_TOKENS)

# Canonical 10-finger touch-typing assignment (0=L_PINKY..4=L_THUMB, 5=R_THUMB..9=R_PINKY)
_CANONICAL_FINGER: dict[str, int] = {
    "q": 0,
    "a": 0,
    "z": 0,
    "!": 0,
    "w": 1,
    "s": 1,
    "x": 1,
    "e": 2,
    "d": 2,
    "c": 2,
    "r": 3,
    "f": 3,
    "v": 3,
    "t": 3,
    "g": 3,
    "b": 3,
    " ": 5,
    "y": 6,
    "h": 6,
    "n": 6,
    "u": 6,
    "j": 6,
    "m": 6,
    "i": 7,
    "k": 7,
    ",": 7,
    "o": 8,
    "l": 8,
    ".": 8,
    "p": 9,
    "'": 9,
    "?": 9,
    "-": 9,
}

# Hand-zone sets for multi-style compatibility (central keys accept either hand)
_CENTRAL_KEYS: frozenset[str] = frozenset({"t", "g", "v", "b", "y", "h", "n"})
_OUTER_FINGERS: tuple[int, ...] = (0, 1, 8, 9)  # L_PINKY, L_RING, R_RING, R_PINKY

# Extra conversational words / contractions guaranteed in lexicon
_CONVERSATIONAL_EXTRAS: tuple[str, ...] = (
    "a",
    "i",
    "don't",
    "i'm",
    "can't",
    "it's",
    "we'll",
    "that's",
    "you're",
    "we're",
    "they're",
    "won't",
    "didn't",
    "wouldn't",
    "couldn't",
    "shouldn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "hasn't",
    "haven't",
    "hadn't",
    "i've",
    "i'll",
    "i'd",
    "you've",
    "you'll",
    "you'd",
    "he's",
    "she's",
    "what's",
    "let's",
    "there's",
    "here's",
    "who's",
    "where's",
    "how's",
    "ain't",
    "y'all",
    "gonna",
    "wanna",
    "gotta",
    "kinda",
    "okay",
    "ok",
    "yeah",
    "yep",
    "nope",
    "pls",
    "thx",
    "btw",
    "fyi",
    "asap",
    "imo",
    "lol",
    "omg",
    "brb",
)

_WORD_RE = re.compile(r"^[a-z][a-z'\-]*[a-z]$|^[a-z]$")

_VALID_TWO_CHAR_WORDS: frozenset[str] = frozenset(
    {
        "am",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "hi",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "no",
        "of",
        "oh",
        "ok",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
    }
)
_EXCLUDED_ROMAN_AND_JUNK: frozenset[str] = frozenset({"ii", "iii", "iv", "vi", "vii", "viii"})

# Module-level caches for lexicon and DistilGPT2 weights
_LEXICON_CACHE: dict[int, EnglishLexicon] = {}
_GPT2_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _build_key_coords_pitch() -> tuple[np.ndarray, np.ndarray]:
    """Return `(33, 2)` physical coordinates in key-pitch units and `(33,)` non-space mask."""
    coords = np.zeros((NUM_PRINTABLE_CLASSES, 2), dtype=np.float32)
    is_nonspace = np.ones(NUM_PRINTABLE_CLASSES, dtype=bool)
    for i, tok in enumerate(PRINTABLE_TOKENS):
        x_m, y_m = _CANONICAL_KEY_POSITIONS[tok]
        coords[i, 0] = x_m / KEY_PITCH
        coords[i, 1] = y_m / KEY_PITCH
        if tok == "space":
            is_nonspace[i] = False
    return coords, is_nonspace


KEY_COORDS_PITCH, NONSPACE_MASK = _build_key_coords_pitch()


def _build_finger_compat_tables() -> tuple[np.ndarray, np.ndarray]:
    """Precompute `P_10f(f | c)` and `P_zone(f | c)` tables of shape `(10, 33)`."""
    p10 = np.full((10, NUM_PRINTABLE_CLASSES), 0.004, dtype=np.float32)
    pzone = np.full((10, NUM_PRINTABLE_CLASSES), 0.015, dtype=np.float32)

    for c_idx, tok in enumerate(PRINTABLE_TOKENS):
        ch = " " if tok == "space" else tok
        if ch == " ":
            # Strict 10f: thumbs primarily, small mass on index
            p10[4, c_idx] = 0.44
            p10[5, c_idx] = 0.44
            p10[3, c_idx] = 0.05
            p10[6, c_idx] = 0.05
            # Zone / multi-style: thumbs + index + middle (handles R_INDEX spacebar typists)
            for f in (3, 4, 5, 6, 7):
                pzone[f, c_idx] = 0.19
        else:
            canon = _CANONICAL_FINGER[ch]
            hand = 0 if canon < 5 else 1
            for f in range(10):
                same_hand = (f < 5) == (hand == 0)
                if f == canon:
                    p10[f, c_idx] = 0.80
                elif same_hand and abs(f - canon) == 1:
                    p10[f, c_idx] = 0.08
                elif same_hand:
                    p10[f, c_idx] = 0.02
                elif ch in _CENTRAL_KEYS and f in (3, 6):
                    p10[f, c_idx] = 0.06

                if same_hand:
                    pzone[f, c_idx] = 0.19 if f not in (4, 5) else 0.05
                elif ch in _CENTRAL_KEYS and f in (2, 3, 6, 7):
                    pzone[f, c_idx] = 0.12

        p10[:, c_idx] /= max(float(p10[:, c_idx].sum()), 1e-8)
        pzone[:, c_idx] /= max(float(pzone[:, c_idx].sum()), 1e-8)

    return p10, pzone


P_FINGER_10F, P_FINGER_ZONE = _build_finger_compat_tables()


@dataclass
class LatticeConfig:
    """Hyperparameters for `WordLatticeLMDecoder` (calibrated ONLY on `val`)."""

    lexicon_size: int = 30_000
    sigma_key: float = 0.60
    alpha_f: float = 0.35
    beta_drift: float = 1.20
    space_high: float = 0.55
    space_low: float = 0.22
    word_break_penalty: float = 0.80
    word_count_penalty: float = 0.50
    missed_space_cost: float = 4.50
    skip_base: float = 2.60
    skip_prob_scale: float = 2.20
    drop_base: float = 3.40
    drop_double_discount: float = 1.60
    drop_fast_discount: float = 0.70
    unigram_weight: float = 0.30
    span_top_k: int = 12
    retrieve_k: int = 80
    dp_nbest: int = 20
    beam_size: int = 20
    lambda_lm: float = 0.45
    lambda_ctc: float = 0.25
    punct_bonus: float = -0.60
    oov_min_score_per_tap: float = -4.20
    oov_penalty: float = 3.50
    min_drift_taps: int = 8
    enable_drift: bool = True
    enable_ctc_rescore: bool = True
    ctc_drift_cutoff: float = 0.35


@dataclass
class LengthBucket:
    words: list[str]
    char_ids: np.ndarray  # (N_L, L) int16
    log_unigram: np.ndarray  # (N_L,) float32


class EnglishLexicon:
    """Fast length-bucketed English word lexicon with log-unigram priors."""

    def __init__(self, word_freqs: dict[str, float], max_word_len: int = 18) -> None:
        self.word_freqs = word_freqs
        self.max_word_len = max_word_len
        buckets_raw: dict[int, list[tuple[str, float]]] = {}
        for w, freq in word_freqs.items():
            if not (1 <= len(w) <= max_word_len):
                continue
            if not all(ch in _CHAR_TO_ID for ch in w):
                continue
            log_p = math.log(max(freq, 1e-10))
            buckets_raw.setdefault(len(w), []).append((w, log_p))

        self.buckets: dict[int, LengthBucket] = {}
        for length, items in buckets_raw.items():
            items.sort(key=lambda pair: -pair[1])
            words = [w for w, _ in items]
            char_ids = np.array(
                [[_CHAR_TO_ID[ch] for ch in w] for w in words],
                dtype=np.int16,
            )
            log_uni = np.array([lp for _, lp in items], dtype=np.float32)
            self.buckets[length] = LengthBucket(
                words=words,
                char_ids=char_ids,
                log_unigram=log_uni,
            )

    def __len__(self) -> int:
        return len(self.word_freqs)


def build_english_lexicon(size: int = 30_000, *, force_rebuild: bool = False) -> EnglishLexicon:
    """Build (and cache) a clean ~30k lowercase English lexicon via `wordfreq`."""
    if not force_rebuild and size in _LEXICON_CACHE:
        return _LEXICON_CACHE[size]

    from wordfreq import top_n_list, word_frequency

    freqs: dict[str, float] = {}
    candidates = top_n_list("en", int(size * 1.6))
    for w in candidates:
        low = w.lower()
        if not _WORD_RE.match(low):
            continue
        if len(low) == 1 and low not in ("a", "i"):
            continue
        if len(low) == 2 and low.isalpha() and low not in _VALID_TWO_CHAR_WORDS:
            continue
        if low in _EXCLUDED_ROMAN_AND_JUNK:
            continue
        if "--" in low or "''" in low or "-'" in low or "'-" in low:
            continue
        if low in freqs:
            continue
        f = float(word_frequency(low, "en"))
        if f <= 0.0:
            continue
        freqs[low] = f
        if len(freqs) >= size:
            break

    for w in _CONVERSATIONAL_EXTRAS:
        low = w.lower()
        if low not in freqs:
            freqs[low] = max(float(word_frequency(low, "en")), 1e-6)

    lex = EnglishLexicon(freqs)
    _LEXICON_CACHE[size] = lex
    return lex


def _build_shift_kernel(
    dx: float,
    dy: float,
    sigma_key: float,
) -> np.ndarray:
    """Gaussian 2D shift matrix `K[c, c']` for mapping observed `c'` to intended `c`."""
    shifted = KEY_COORDS_PITCH + np.array([dx, dy], dtype=np.float32)
    diff = shifted[:, None, :] - KEY_COORDS_PITCH[None, :, :]  # (33, 33, 2)
    dist2 = np.sum(diff * diff, axis=-1)
    inv_2s2 = 1.0 / max(2.0 * sigma_key * sigma_key, 1e-6)
    k = np.exp(-dist2 * inv_2s2).astype(np.float32)
    # Keep space isolated from alpha/punct keys
    k[:, SPACE_IDX] = 0.0
    k[SPACE_IDX, :] = 0.0
    k[SPACE_IDX, SPACE_IDX] = 1.0
    row_sum = np.maximum(k.sum(axis=1, keepdims=True), 1e-8)
    return k / row_sum


def compute_shifted_key_log_probs(
    key_probs_33: np.ndarray,
    event_finger_probs: np.ndarray,
    delta_l: tuple[float, float] = (0.0, 0.0),
    delta_r: tuple[float, float] = (0.0, 0.0),
    *,
    sigma_key: float = 0.60,
    delta_zero_blend: float | None = None,
) -> np.ndarray:
    """Compute `(K, 33)` symmetric log `P_shifted(c | k, delta_h)` per tap.

    Applies the exact same Gaussian shift kernel at `(0, 0)` and non-zero `(dx, dy)` so
    `(0, 0)` gets no artificial entropy advantage during 2D drift self-calibration.
    """
    _ = delta_zero_blend  # deprecated: kept for backward-compat kwargs
    k_len = key_probs_33.shape[0]
    if k_len == 0:
        return np.zeros((0, NUM_PRINTABLE_CLASSES), dtype=np.float32)

    kp = np.clip(key_probs_33.astype(np.float32), 1e-7, 1.0)
    kp /= np.maximum(kp.sum(axis=1, keepdims=True), 1e-8)
    left_mask = event_finger_probs[:, :5].sum(axis=1) >= 0.5

    out = np.empty_like(kp)
    for mask, delta in ((left_mask, delta_l), (~left_mask, delta_r)):
        if not np.any(mask):
            continue
        dx, dy = float(delta[0]), float(delta[1])
        ker = _build_shift_kernel(dx, dy, sigma_key)
        p_sh = kp[mask] @ ker.T  # (n_h, 33): sum_{c'} P_key(c'|k) * K[c, c']
        p_sh = np.clip(p_sh, 1e-7, 1.0)
        p_sh /= np.maximum(p_sh.sum(axis=1, keepdims=True), 1e-8)
        out[mask] = p_sh

    return np.log(np.clip(out, 1e-7, 1.0)).astype(np.float32)


def estimate_style_strictness(event_finger_probs: np.ndarray) -> float:
    """Estimate `w_strict in [0.10, 0.90]` from observed outer-finger (`L/R PINKY, RING`) usage."""
    if event_finger_probs.shape[0] == 0:
        return 0.50
    outer_mass = float(event_finger_probs[:, _OUTER_FINGERS].sum(axis=1).mean())
    w_strict = 0.10 + (outer_mass / 0.25) * 0.80
    return float(np.clip(w_strict, 0.10, 0.90))


def compute_finger_mix_log_probs(
    event_finger_probs: np.ndarray,
    *,
    w_strict: float | None = None,
) -> tuple[np.ndarray, float]:
    """Compute `(K, 33)` expected log `P_finger_mix(f | c)` weighted by `event_finger_probs`."""
    if w_strict is None:
        w_strict = estimate_style_strictness(event_finger_probs)
    p_mix = w_strict * P_FINGER_10F + (1.0 - w_strict) * P_FINGER_ZONE
    log_p_mix = np.log(np.clip(p_mix, 1e-7, 1.0)).astype(np.float32)  # (10, 33)
    if event_finger_probs.shape[0] == 0:
        return np.zeros((0, NUM_PRINTABLE_CLASSES), dtype=np.float32), w_strict
    fp = np.clip(event_finger_probs.astype(np.float32), 0.0, 1.0)
    fp /= np.maximum(fp.sum(axis=1, keepdims=True), 1e-8)
    # Soft expectation: sum_f P(f | tap_k) * log P_finger_mix(f | c)
    return (fp @ log_p_mix).astype(np.float32), w_strict


def compute_space_probs(
    key_probs_33: np.ndarray,
    event_finger_probs: np.ndarray,
) -> np.ndarray:
    """Compute per-tap spacebar probability combining key head + thumb probability."""
    if key_probs_33.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    thumb_p = 0.85 * (event_finger_probs[:, 4] + event_finger_probs[:, 5])
    return np.maximum(key_probs_33[:, SPACE_IDX], thumb_p).astype(np.float32)


def _banded_edit_dp(
    char_ids: np.ndarray,
    emit_lp: np.ndarray,
    skip_costs: np.ndarray,
    dt_frames: np.ndarray,
    cfg: LatticeConfig,
    band: int = 2,
) -> float:
    """Banded Levenshtein-Viterbi alignment score (higher is better) for word vs tap span."""
    w_len = int(char_ids.shape[0])
    s_len = int(emit_lp.shape[0])
    if abs(w_len - s_len) > band + 1:
        return -1e9

    neg_inf = -1e9
    dp = np.full((w_len + 1, s_len + 1), neg_inf, dtype=np.float32)
    dp[0, 0] = 0.0
    for k in range(1, min(s_len, band) + 1):
        dp[0, k] = dp[0, k - 1] - skip_costs[k - 1]
    for i in range(1, min(w_len, band) + 1):
        drop_c = cfg.drop_base
        if i >= 2 and char_ids[i - 1] == char_ids[i - 2]:
            drop_c -= cfg.drop_double_discount
        dp[i, 0] = dp[i - 1, 0] - drop_c

    for i in range(1, w_len + 1):
        cid = int(char_ids[i - 1])
        is_double = i >= 2 and char_ids[i - 1] == char_ids[i - 2]
        k_lo = max(1, i - band)
        k_hi = min(s_len, i + band)
        for k in range(k_lo, k_hi + 1):
            # 1) Match char i-1 to tap k-1
            best = dp[i - 1, k - 1] + emit_lp[k - 1, cid]
            # 2) Skip phantom tap k-1
            cand_skip = dp[i, k - 1] - skip_costs[k - 1]
            if cand_skip > best:
                best = cand_skip
            # 3) Drop/merge missing char i-1
            drop_c = cfg.drop_base
            if is_double:
                drop_c -= cfg.drop_double_discount
            if k - 1 < dt_frames.shape[0] and dt_frames[k - 1] < 5.0:
                drop_c -= cfg.drop_fast_discount
            cand_drop = dp[i - 1, k] - max(drop_c, 0.3)
            if cand_drop > best:
                best = cand_drop
            dp[i, k] = best

    return float(dp[w_len, s_len])


def _load_distilgpt2(
    model_name: str = "distilgpt2",
    device: torch.device | str = "cpu",
) -> tuple[Any, Any]:
    """Load and cache pretrained causal LM + tokenizer (`distilgpt2`)."""
    dev = torch.device(device)
    key = (model_name, str(dev))
    if key in _GPT2_CACHE:
        return _GPT2_CACHE[key]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model.to(dev).eval()
    _GPT2_CACHE[key] = (model, tokenizer)
    return model, tokenizer


class WordLatticeLMDecoder(nn.Module):
    """Spatial-drift-adaptive Word-Lattice + KV-cached `distilgpt2` beam decoder."""

    def __init__(
        self,
        *,
        cfg: LatticeConfig | None = None,
        lexicon: EnglishLexicon | None = None,
        lm_model_name: str = "distilgpt2",
        load_lm: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else LatticeConfig()
        self.lexicon = (
            lexicon if lexicon is not None else build_english_lexicon(self.cfg.lexicon_size)
        )
        self.lm_model_name = lm_model_name
        self._lm_device = torch.device(device)
        self._lm: Any | None = None
        self._lm_tok: Any | None = None
        if load_lm:
            self.ensure_lm_loaded(self._lm_device)

    def ensure_lm_loaded(self, device: torch.device | str | None = None) -> None:
        dev = torch.device(device) if device is not None else self._lm_device
        if self._lm is None or self._lm_device != dev:
            self._lm_device = dev
            self._lm, self._lm_tok = _load_distilgpt2(self.lm_model_name, dev)

    def to(self, *args: Any, **kwargs: Any) -> WordLatticeLMDecoder:
        super().to(*args, **kwargs)
        dev = None
        for a in args:
            if isinstance(a, (torch.device, str)):
                dev = torch.device(a)
                break
        if dev is None and "device" in kwargs and kwargs["device"] is not None:
            dev = torch.device(kwargs["device"])
        if dev is not None:
            self._lm_device = dev
            if self._lm is not None:
                self._lm, self._lm_tok = _load_distilgpt2(self.lm_model_name, dev)
        return self

    def retrieve_span_candidates(
        self,
        emit_lp: np.ndarray,
        tap_probs: np.ndarray,
        dt_frames: np.ndarray,
        *,
        top_k: int | None = None,
        allow_trailing_punct: bool = False,
        key_probs_last: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        """Retrieve top-K lexicon words for a non-space tap span using vectorized + banded DP."""
        k_top = self.cfg.span_top_k if top_k is None else top_k
        s_len = emit_lp.shape[0]
        if s_len == 0:
            return []

        cfg = self.cfg
        skip_costs = cfg.skip_base + cfg.skip_prob_scale * np.clip(tap_probs, 0.0, 1.0)
        scored: list[tuple[str, float]] = []

        # If trailing tap looks strongly like punctuation, also try stripping last tap
        punct_suffix = ""
        if allow_trailing_punct and key_probs_last is not None and s_len >= 2:
            best_pid = max(_PUNCT_IDS, key=lambda idx: float(key_probs_last[idx]))
            if float(key_probs_last[best_pid]) >= 0.22:
                punct_suffix = PRINTABLE_TOKENS[best_pid]

        lo_len = max(1, s_len - 2)
        hi_len = min(self.lexicon.max_word_len, s_len + 2)
        cols = np.arange(s_len, dtype=np.int32)

        for w_len in range(lo_len, hi_len + 1):
            bucket = self.lexicon.buckets.get(w_len)
            if bucket is None:
                continue
            n_w = bucket.char_ids.shape[0]
            if w_len == s_len:
                # Exact vectorized match score across all words of this length
                pos_scores = emit_lp[cols[None, :], bucket.char_ids].sum(axis=1)
                fast_scores = pos_scores + cfg.unigram_weight * bucket.log_unigram
            else:
                # Fast length-aligned approximation to prune before banded DP
                m_len = min(w_len, s_len)
                mapped_w = np.linspace(0, w_len - 1, m_len).round().astype(np.int32)
                mapped_s = np.linspace(0, s_len - 1, m_len).round().astype(np.int32)
                approx = emit_lp[mapped_s[None, :], bucket.char_ids[:, mapped_w]].sum(axis=1)
                len_pen = abs(w_len - s_len) * (cfg.drop_base if w_len > s_len else cfg.skip_base)
                fast_scores = approx - 0.55 * len_pen + cfg.unigram_weight * bucket.log_unigram

            r_k = min(cfg.retrieve_k, n_w)
            top_idx = np.argpartition(-fast_scores, r_k - 1)[:r_k]
            top_idx = top_idx[np.argsort(-fast_scores[top_idx])]

            if w_len == s_len:
                for idx in top_idx[: max(k_top, 12)]:
                    scored.append((bucket.words[idx], float(fast_scores[idx])))
                # Also run banded DP on top-16 in case swap/double exists
                for idx in top_idx[:16]:
                    dp_s = _banded_edit_dp(
                        bucket.char_ids[idx], emit_lp, skip_costs, dt_frames, cfg, band=2
                    )
                    dp_tot = dp_s + cfg.unigram_weight * float(bucket.log_unigram[idx])
                    if dp_tot > float(fast_scores[idx]) + 0.05:
                        scored.append((bucket.words[idx], dp_tot))
            else:
                for idx in top_idx[: min(r_k, 32)]:
                    dp_s = _banded_edit_dp(
                        bucket.char_ids[idx], emit_lp, skip_costs, dt_frames, cfg, band=2
                    )
                    dp_tot = dp_s + cfg.unigram_weight * float(bucket.log_unigram[idx])
                    scored.append((bucket.words[idx], dp_tot))

        # Deduplicate keeping best score per word
        best_map: dict[str, float] = {}
        for w, sc in scored:
            if w not in best_map or sc > best_map[w]:
                best_map[w] = sc

        if punct_suffix and s_len >= 2:
            sub_cands = self.retrieve_span_candidates(
                emit_lp[:-1],
                tap_probs[:-1],
                dt_frames[:-1],
                top_k=4,
                allow_trailing_punct=False,
            )
            for w, sc in sub_cands:
                pw = w + punct_suffix
                p_sc = sc - cfg.punct_bonus
                if pw not in best_map or p_sc > best_map[pw]:
                    best_map[pw] = p_sc

        ranked = sorted(best_map.items(), key=lambda item: -item[1])
        return ranked[:k_top]

    def _fast_span_best_score(self, emit_lp: np.ndarray) -> float:
        """Ultra-fast same-length top-1 lexicon score used for 2D drift coordinate ascent."""
        s_len = emit_lp.shape[0]
        if s_len == 0:
            return 0.0
        bucket = self.lexicon.buckets.get(s_len)
        if bucket is None:
            return -20.0
        cols = np.arange(s_len, dtype=np.int32)
        pos_scores = emit_lp[cols[None, :], bucket.char_ids].sum(axis=1)
        tot = pos_scores + self.cfg.unigram_weight * bucket.log_unigram
        return float(tot.max())

    def estimate_spatial_drift(
        self,
        key_probs_33: np.ndarray,
        event_finger_probs: np.ndarray,
        space_probs: np.ndarray,
        finger_lp: np.ndarray,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Unsupervised per-hand 2D spatial drift self-calibration via coordinate ascent."""
        cfg = self.cfg
        dx_grid = (-1.0, -0.5, 0.0, 0.5, 1.0)
        dy_grid = (-0.5, 0.0, 0.5)

        k_len = key_probs_33.shape[0]
        if k_len < cfg.min_drift_taps:
            return (0.0, 0.0), (0.0, 0.0)

        # Segment taps at high-confidence spaces for drift scoring
        spans: list[tuple[int, int]] = []
        start = 0
        for k in range(k_len):
            if space_probs[k] >= cfg.space_high:
                if k > start:
                    spans.append((start, k))
                start = k + 1
        if k_len > start:
            spans.append((start, k_len))
        # Filter to informative word spans (len 2..12)
        spans = [(s, e) for (s, e) in spans if 2 <= (e - s) <= 12]
        if not spans:
            return (0.0, 0.0), (0.0, 0.0)

        def eval_pair(dl: tuple[float, float], dr: tuple[float, float]) -> float:
            k_lp = compute_shifted_key_log_probs(
                key_probs_33,
                event_finger_probs,
                dl,
                dr,
                sigma_key=cfg.sigma_key,
            )
            emit = k_lp + cfg.alpha_f * finger_lp
            score = sum(self._fast_span_best_score(emit[s:e]) for s, e in spans)
            prior = cfg.beta_drift * (dl[0] ** 2 + dl[1] ** 2 + dr[0] ** 2 + dr[1] ** 2)
            return score - prior

        dl = (0.0, 0.0)
        dr = (0.0, 0.0)
        best = eval_pair(dl, dr)

        for _ in range(2):
            improved = False
            for cand_dx in dx_grid:
                for cand_dy in dy_grid:
                    cand_dl = (cand_dx, cand_dy)
                    sc = eval_pair(cand_dl, dr)
                    if sc > best + 1e-4:
                        best = sc
                        dl = cand_dl
                        improved = True
            for cand_dx in dx_grid:
                for cand_dy in dy_grid:
                    cand_dr = (cand_dx, cand_dy)
                    sc = eval_pair(dl, cand_dr)
                    if sc > best + 1e-4:
                        best = sc
                        dr = cand_dr
                        improved = True
            if not improved:
                break

        return dl, dr

    def _oov_fallback_word(self, emit_lp_span: np.ndarray) -> tuple[str, float]:
        """Raw argmax character string (non-space) when lexicon confidence is very low."""
        masked = emit_lp_span.copy()
        masked[:, SPACE_IDX] = -1e9
        ids = np.argmax(masked, axis=1)
        word = "".join(PRINTABLE_TOKENS[int(i)] for i in ids)
        score = float(masked[np.arange(masked.shape[0]), ids].sum()) - self.cfg.oov_penalty
        return word, score

    def _tap_sync_topological_dp(
        self,
        emit_lp: np.ndarray,
        key_probs_33: np.ndarray,
        space_probs: np.ndarray,
        tap_probs: np.ndarray,
        dt_frames: np.ndarray,
    ) -> list[tuple[float, list[str]]]:
        """Tap-synchronous topological DP where every path in `dp[t]` covers exact taps `0..t-1`.

        Returns top `dp_nbest` complete phrase hypotheses `(score, words)` at `dp[K]`.
        """
        cfg = self.cfg
        k_len = emit_lp.shape[0]
        if k_len == 0:
            return []

        log_sp = np.log(np.clip(space_probs, 1e-5, 1.0)).astype(np.float32)
        log_nsp = np.log(np.clip(1.0 - space_probs, 1e-5, 1.0)).astype(np.float32)
        # Prefix sum of non-space log-probs for O(1) span queries
        pref_nsp = np.zeros(k_len + 1, dtype=np.float32)
        pref_nsp[1:] = np.cumsum(log_nsp)

        # Precompute hard word segments bounded by high-confidence spaces
        hi_mask = space_probs >= cfg.space_high
        amb_indices = [k for k in range(k_len) if cfg.space_low <= space_probs[k] < cfg.space_high]
        amb_set = set(amb_indices)

        # Find end of each hard segment starting at or after u
        # Candidate end positions v from start u are segment end + any ambiguous space in segment
        def seg_end_from(u: int) -> int:
            v = u
            while v < k_len and not hi_mask[v]:
                v += 1
            return v

        dp: list[list[tuple[float, tuple[str, ...]]]] = [[] for _ in range(k_len + 1)]
        dp[0] = [(0.0, ())]

        def push(node: int, score: float, words: tuple[str, ...]) -> None:
            dp[node].append((score, words))

        def prune(node: int) -> None:
            if not dp[node]:
                return
            best: dict[tuple[str, ...], float] = {}
            for sc, ws in dp[node]:
                if ws not in best or sc > best[ws]:
                    best[ws] = sc
            top = sorted(best.items(), key=lambda it: -it[1])[: cfg.dp_nbest]
            dp[node] = [(sc, ws) for ws, sc in top]

        # Span retrieval cache so repeated queries across beams are O(1)
        span_cache: dict[tuple[int, int, bool], list[tuple[str, float]]] = {}

        def get_span_words(s: int, e: int, allow_p: bool) -> list[tuple[str, float]]:
            key = (s, e, allow_p)
            if key in span_cache:
                return span_cache[key]
            cands = self.retrieve_span_candidates(
                emit_lp[s:e],
                tap_probs[s:e],
                dt_frames[s:e],
                top_k=cfg.span_top_k,
                allow_trailing_punct=allow_p,
                key_probs_last=key_probs_33[e - 1] if e > 0 else None,
            )
            # Add OOV fallback when best lexicon candidate confidence per tap is very low
            span_len = e - s
            if (
                not cands or (cands[0][1] / max(span_len, 1)) < cfg.oov_min_score_per_tap
            ) and span_len >= 1:
                oov_w, oov_sc = self._oov_fallback_word(emit_lp[s:e])
                if oov_w and all(w != oov_w for w, _ in cands):
                    cands = [*cands, (oov_w, oov_sc)]
            span_cache[key] = cands
            return cands

        for u in range(k_len):
            prune(u)
            if not dp[u]:
                continue

            # Transition A: treat tap u as a space delimiter (u -> u + 1)
            if space_probs[u] >= cfg.space_low:
                sp_score = float(log_sp[u]) - cfg.word_break_penalty
                for sc, ws in dp[u]:
                    push(u + 1, sc + sp_score, ws)

            # High-confidence space taps cannot start a word span
            if hi_mask[u]:
                continue

            # Build allowed word end boundaries v within the current hard segment
            hard_e = seg_end_from(u)
            cand_ends: list[int] = [hard_e]
            local_amb = [m for m in range(u + 1, hard_e) if m in amb_set]
            for m in local_amb[:3]:
                cand_ends.append(m)
            cand_ends = sorted(set(e for e in cand_ends if e > u and (e - u) <= 18))

            for v in cand_ends:
                span_len = v - u
                nsp_sum = float(pref_nsp[v] - pref_nsp[u])
                allow_p = v == k_len or hi_mask[v]

                # Transition B: single word covering exact taps [u, v)
                cands = get_span_words(u, v, allow_p)
                for sc, ws in dp[u]:
                    for w, w_sc in cands[: cfg.span_top_k]:
                        push(
                            v,
                            sc + w_sc + nsp_sum - cfg.word_count_penalty,
                            ws + (w,),
                        )

                # Transition C: missed-space 2-word split across [u, v) for long spans (>= 6 taps)
                if span_len >= 6 and v == hard_e and not local_amb:
                    inner = list(range(u + 1, v))
                    inner.sort(key=lambda idx: -float(space_probs[idx]))
                    for m in inner[:2]:
                        left_cands = get_span_words(u, m, False)[:4]
                        right_cands = get_span_words(m, v, allow_p)[:4]
                        # Require len >= 2 unless high-confidence "i" or "a"
                        valid_left = [
                            (w, s_)
                            for w, s_ in left_cands
                            if len(w) >= 2 or (w in ("i", "a") and (m - u) == 1)
                        ]
                        valid_right = [
                            (w, s_)
                            for w, s_ in right_cands
                            if len(w) >= 2 or (w in ("i", "a") and (v - m) == 1)
                        ]
                        if not valid_left or not valid_right:
                            continue
                        split_pen = nsp_sum - cfg.missed_space_cost - 2.0 * cfg.word_count_penalty
                        for sc, ws in dp[u][:8]:
                            for lw, lsc in valid_left[:2]:
                                for rw, rsc in valid_right[:2]:
                                    push(
                                        v,
                                        sc + lsc + rsc + split_pen,
                                        ws + (lw, rw),
                                    )

        prune(k_len)
        return [(sc, list(ws)) for sc, ws in dp[k_len]]

    @torch.no_grad()
    def _lm_score_extensions(
        self,
        prefix_ids: list[int],
        past_key_values: Any | None,
        next_logits: torch.Tensor | None,
        words: list[str],
    ) -> list[tuple[float, list[int], Any, torch.Tensor]]:
        """Score a batch of candidate word continuations with KV-cached `distilgpt2`."""
        if self._lm is None or self._lm_tok is None or not words:
            return [(0.0, prefix_ids, past_key_values, next_logits) for _ in words]

        tok = self._lm_tok
        model = self._lm
        dev = self._lm_device

        # Prime prefix KV cache if needed
        if past_key_values is None or next_logits is None:
            ids = prefix_ids if prefix_ids else [tok.bos_token_id or tok.eos_token_id]
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            out = model(input_ids=inp, use_cache=True)
            past_key_values = out.past_key_values
            next_logits = out.logits[0, -1].float()

        results: list[tuple[float, list[int], Any, torch.Tensor]] = []
        prefix_has_text = len(prefix_ids) > 1

        # Tokenize candidate words
        word_toks: list[list[int]] = []
        for w in words:
            if not w:
                word_toks.append([])
                continue
            piece = (" " + w) if prefix_has_text else w
            wids = tok.encode(piece, add_special_tokens=False)
            word_toks.append(wids)

        # Score first token directly from cached `next_logits` (zero forward pass!)
        log_probs_0 = F.log_softmax(next_logits, dim=-1)

        # For single-token words, no forward pass needed until they survive beam pruning!
        for wids in word_toks:
            if not wids:
                results.append((0.0, prefix_ids, past_key_values, next_logits))
                continue
            sc = float(log_probs_0[wids[0]].item())
            if len(wids) == 1:
                results.append((sc, prefix_ids + wids, None, None))
            else:
                # Score remaining subword tokens for multi-token words with a tiny single step
                inp = torch.tensor([prefix_ids + wids], dtype=torch.long, device=dev)
                out = model(input_ids=inp, use_cache=False)
                logits = out.logits[0].float()
                start_pos = len(prefix_ids) - 1
                sub_lp = F.log_softmax(logits[start_pos : start_pos + len(wids)], dim=-1)
                tot = sum(float(sub_lp[j, wids[j]].item()) for j in range(len(wids)))
                results.append((tot, prefix_ids + wids, None, None))

        return results

    @torch.no_grad()
    def _batch_score_sentences_lm(self, sentences: list[str], pre_text: str = "") -> list[float]:
        """Fast batched `distilgpt2` log-prob scoring for a list of candidate phrases."""
        if self._lm is None or self._lm_tok is None or not sentences:
            return [0.0] * len(sentences)
        tok = self._lm_tok
        model = self._lm
        dev = self._lm_device
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        bos = tok.bos_token_id or tok.eos_token_id
        pre_clean = pre_text.strip()
        pre_ids = tok.encode(pre_clean, add_special_tokens=False) if pre_clean else []
        prompt_ids = [bos] + pre_ids

        seqs: list[list[int]] = []
        for s in sentences:
            text = (" " + s) if pre_clean else s
            c_ids = tok.encode(text, add_special_tokens=False) if s else []
            seqs.append(prompt_ids + c_ids)

        max_l = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), max_l), tok.pad_token_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=dev)
        for i, x in enumerate(seqs):
            inp[i, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            mask[i, : len(x)] = 1

        logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits.float()
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        p_len = len(prompt_ids)
        scores: list[float] = []
        for i, x in enumerate(seqs):
            if len(x) <= p_len:
                scores.append(0.0)
                continue
            target = inp[i, p_len : len(x)]
            lp_slice = log_probs[i, p_len - 1 : len(x) - 1]
            tok_lp = lp_slice.gather(1, target.unsqueeze(1)).squeeze(1)
            scores.append(float(tok_lp.sum().item()))
        return scores

    def _run_lattice_beam(
        self,
        adj: dict[int, list[tuple[int, list[tuple[str, float]], float]]],
        start_node: int,
        target_node: int,
        *,
        pre_text: str = "",
        use_lm: bool = True,
    ) -> list[tuple[str, float]]:
        """Beam search over word lattice DAG scored by lexicon emission + `distilgpt2`."""
        cfg = self.cfg
        # Topologically expand nodes using sorted standard keys (plus virtual split keys)
        beams: list[tuple[float, float, int, list[str]]] = [(0.0, 0.0, start_node, [])]
        # tuple: (total_score, emission_score, node, words_list)
        finished: list[tuple[float, list[str]]] = []

        max_steps = 40
        for _ in range(max_steps):
            if not beams:
                break
            expanded: list[tuple[float, float, int, list[str]]] = []
            need_expand = False
            for tot_sc, em_sc, node, words in beams:
                if node == target_node:
                    finished.append((tot_sc, words))
                    continue
                edges = adj.get(node)
                if not edges:
                    finished.append((tot_sc, words))
                    continue
                need_expand = True
                for nxt, cands, arc_bonus in edges:
                    for w, w_sc in cands:
                        new_words = words + ([w] if w else [])
                        new_em = em_sc + w_sc + arc_bonus
                        expanded.append((new_em, new_em, nxt, new_words))

            if not need_expand:
                break

            # Pre-prune by emission score before batched LM scoring
            expanded.sort(key=lambda b: -b[1])
            pool = expanded[: max(cfg.beam_size * 3, 24)]

            if use_lm and cfg.lambda_lm > 0.0 and self._lm is not None:
                texts = [" ".join(b[3]) for b in pool]
                lm_scores = self._batch_score_sentences_lm(texts, pre_text=pre_text)
                rescored = [
                    (b[1] + cfg.lambda_lm * lm_sc, b[1], b[2], b[3])
                    for b, lm_sc in zip(pool, lm_scores, strict=True)
                ]
                rescored.sort(key=lambda b: -b[0])
                beams = rescored[: cfg.beam_size]
            else:
                beams = pool[: cfg.beam_size]

        for tot_sc, _em_sc, _node, words in beams:
            finished.append((tot_sc, words))

        # Deduplicate keeping best score per sentence
        best_sent: dict[str, float] = {}
        for sc, words in finished:
            text = " ".join(words).strip()
            if text not in best_sent or sc > best_sent[text]:
                best_sent[text] = sc
        return sorted(best_sent.items(), key=lambda item: -item[1])

    def decode(
        self,
        key_probs_33: np.ndarray,
        event_finger_probs: np.ndarray,
        tap_probs: np.ndarray,
        dt_frames: np.ndarray | None = None,
        *,
        pre_text: str = "",
        ctc_log_probs: torch.Tensor | np.ndarray | None = None,
        enable_drift: bool | None = None,
        enable_ctc_rescore: bool | None = None,
        cached_drift: tuple[tuple[float, float], tuple[float, float]] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Tap-synchronous word-lattice DP + single-pass batched `distilgpt2` + CTC rescoring."""
        cfg = self.cfg
        k_len = key_probs_33.shape[0]
        if k_len == 0:
            return {
                "text": "",
                "candidates": [],
                "delta_l": (0.0, 0.0),
                "delta_r": (0.0, 0.0),
                "w_strict": 0.50,
            }

        if dt_frames is None:
            dt_frames = np.full(k_len, 10.0, dtype=np.float32)
        else:
            dt_frames = np.asarray(dt_frames, dtype=np.float32)

        use_drift = cfg.enable_drift if enable_drift is None else enable_drift
        use_ctc = cfg.enable_ctc_rescore if enable_ctc_rescore is None else enable_ctc_rescore

        space_probs = compute_space_probs(key_probs_33, event_finger_probs)
        finger_lp, w_strict = compute_finger_mix_log_probs(event_finger_probs)

        if not use_drift:
            dl, dr = (0.0, 0.0), (0.0, 0.0)
        elif cached_drift is not None:
            dl, dr = cached_drift
        else:
            dl, dr = self.estimate_spatial_drift(
                key_probs_33, event_finger_probs, space_probs, finger_lp
            )

        key_lp = compute_shifted_key_log_probs(
            key_probs_33,
            event_finger_probs,
            dl,
            dr,
            sigma_key=cfg.sigma_key,
        )
        emit_lp = key_lp + cfg.alpha_f * finger_lp

        nbest = self._tap_sync_topological_dp(
            emit_lp, key_probs_33, space_probs, tap_probs, dt_frames
        )
        # Deduplicate complete phrase hypotheses
        best_sent: dict[str, float] = {}
        for sc, words in nbest:
            text = " ".join(w for w in words if w).strip()
            if text and (text not in best_sent or sc > best_sent[text]):
                best_sent[text] = sc
        ranked = sorted(best_sent.items(), key=lambda it: -it[1])[: cfg.beam_size]

        # Single-pass batched distilgpt2 forward pass over all <= 20 complete hypotheses
        if ranked and cfg.lambda_lm > 0.0 and self._lm is not None:
            texts = [t for t, _ in ranked]
            lm_scores = self._batch_score_sentences_lm(texts, pre_text=pre_text)
            ranked = [
                (t, sc + cfg.lambda_lm * lm_sc)
                for (t, sc), lm_sc in zip(ranked, lm_scores, strict=True)
            ]
            ranked.sort(key=lambda it: -it[1])

        # Optional continuous-frame CTC rescoring when drift is small
        max_drift = max(math.hypot(dl[0], dl[1]), math.hypot(dr[0], dr[1]))
        if (
            use_ctc
            and cfg.lambda_ctc > 0.0
            and ctc_log_probs is not None
            and max_drift < cfg.ctc_drift_cutoff
            and ranked
        ):
            ctc_t = (
                ctc_log_probs
                if isinstance(ctc_log_probs, torch.Tensor)
                else torch.from_numpy(np.asarray(ctc_log_probs, dtype=np.float32))
            )
            ranked = [(t, sc + cfg.lambda_ctc * score_ctc_per_char(ctc_t, t)) for t, sc in ranked]
            ranked.sort(key=lambda it: -it[1])

        cands = [t for t, _ in ranked[:top_k] if t]
        return {
            "text": cands[0] if cands else "",
            "candidates": cands,
            "delta_l": dl,
            "delta_r": dr,
            "w_strict": round(w_strict, 4),
        }
