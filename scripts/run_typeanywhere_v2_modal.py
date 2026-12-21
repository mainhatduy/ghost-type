"""Modal runner for GhostType v2 (per-finger Conformer + Flan-T5-Small + CTC rescoring).

Usage (profile redboyvn1789):
  env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uvx --from 'modal==1.6.4' \
      modal run --profile redboyvn1789 scripts/run_typeanywhere_v2_modal.py --mode smoke
  env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uvx --from 'modal==1.6.4' \
      modal run --profile redboyvn1789 scripts/run_typeanywhere_v2_modal.py --mode full
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ghosttype-typeanywhere-v2"
VOL_NAME = "ghosttype-research-vol"
VOL_PATH = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "torch>=2.4.0",
        "transformers>=4.46.0",
        "datasets>=3.0.0",
        "sentencepiece>=0.2.0",
        "accelerate>=1.0.0",
        "pydantic>=2.7.0",
        "pyyaml>=6.0",
    )
    .add_local_dir("research", remote_path="/app/research")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_CLEAN_RE = re.compile(r"[^a-z .,?'!-]+")
_NON_THUMB_SPACE = (1, 2, 3, 6, 7)


def _link_reference_dir() -> None:
    ref_dst = Path("/app/outputs/reference")
    ref_src = Path(VOL_PATH) / "reference"
    ref_dst.parent.mkdir(parents=True, exist_ok=True)
    if ref_dst.is_symlink() or ref_dst.exists():
        return
    ref_dst.symlink_to(ref_src)


def _load_wikitext_sentences(
    max_sentences: int,
    *,
    min_chars: int = 18,
    max_chars: int = 68,
    min_words: int = 4,
    max_words: int = 13,
    smoke: bool = False,
    seed: int = 20261221,
) -> tuple[list[str], dict[str, int]]:
    """Load leakage-filtered English sentences from wikitext-103-raw-v1."""
    from research.typeanywhere_v1.corpus import (
        TRAIN_PHRASES,
        forbidden_fivegrams,
        is_lm_phrase_allowed,
    )

    blocked_phrases, blocked_5 = forbidden_fivegrams()
    stats = {"source_sentences": 0, "filtered_out": 0, "kept": 0}
    seen: set[str] = set()
    kept: list[str] = []

    def _try_add(raw: str) -> None:
        cleaned = _CLEAN_RE.sub(" ", raw.lower())
        cleaned = " ".join(cleaned.split()).strip(" .,-?!'")
        if not (min_chars <= len(cleaned) <= max_chars):
            return
        words = cleaned.split()
        if not (min_words <= len(words) <= max_words):
            return
        if cleaned in seen:
            return
        stats["source_sentences"] += 1
        if not is_lm_phrase_allowed(cleaned, blocked_phrases, blocked_5):
            stats["filtered_out"] += 1
            return
        seen.add(cleaned)
        kept.append(cleaned)

    if smoke:
        for p in TRAIN_PHRASES:
            _try_add(p)
        rng = random.Random(seed)
        rng.shuffle(kept)
        stats["kept"] = len(kept)
        return kept[:max_sentences], stats

    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    for row in ds:
        txt = row.get("text", "").strip()
        if len(txt) < 20 or txt.startswith("="):
            continue
        for sent in re.split(r"[.!?]+", txt):
            _try_add(sent)
            if len(kept) >= max_sentences:
                break
        if len(kept) >= max_sentences:
            break

    rng = random.Random(seed)
    rng.shuffle(kept)
    stats["kept"] = len(kept)
    return kept, stats


def _make_warmup_cosine(
    optimizer: Any,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> Any:
    import torch

    warmup = max(int(warmup_steps), 0)
    total = max(int(total_steps), 1)

    def lr_fn(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        prog = min(max(float(step - warmup) / float(total - warmup), 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)


@app.function(
    cpu=16,
    memory=16384,
    timeout=1800,
    volumes={VOL_PATH: vol},
)
def generate_data_v2_remote(mode: str = "smoke", seed: int = 20261221) -> dict[str, Any]:
    """Generate v2 dataset (3,600 unique train / locked 250 val / locked 250 test)."""
    import sys

    sys.path.insert(0, "/app")
    _link_reference_dir()

    from research.typeanywhere_v1.dataset import build_episode_splits

    smoke = mode == "smoke"
    t0 = time.time()
    extra_phrases: list[str] | None = None
    phrase_stats: dict[str, int] = {}
    if not smoke:
        extra_phrases, phrase_stats = _load_wikitext_sentences(
            max_sentences=4000,
            min_chars=18,
            max_chars=68,
            min_words=4,
            max_words=13,
            smoke=False,
            seed=seed,
        )

    out_dir = Path(VOL_PATH) / "data_v2" / mode
    manifest = build_episode_splits(
        out_dir,
        smoke=smoke,
        workers=4 if smoke else 16,
        seed=seed,
        extra_train_phrases=extra_phrases,
    )
    vol.commit()
    return {
        "mode": mode,
        "counts": manifest["counts"],
        "phrase_stats": phrase_stats,
        "elapsed_s": round(time.time() - t0, 2),
        "data_dir": str(out_dir),
    }


def _build_fast_style_tables(seed: int) -> tuple[list[dict[str, int]], dict[int, list[int]]]:
    """Precompute fast char->finger lookup tables for all 5 styles + QWERTY neighbors."""
    import numpy as np

    from research.sim_v1.keyboard import VirtualKeyboard
    from research.sim_v1.persona import STYLE_BUCKETS, plan_keystrokes, sample_persona
    from research.typeanywhere_v1.dataset import PRINTABLE_TOKENS, TOKEN_TO_PRINTABLE_IDX

    rng = np.random.default_rng(seed)
    tables: list[dict[str, int]] = []
    for style in STYLE_BUCKETS:
        persona = sample_persona(f"fast_{style}", rng, style_bucket=style)
        object.__setattr__(persona, "typo_prob", 0.0)
        kb = VirtualKeyboard(persona.keyboard_transform)
        fmap: dict[str, int] = {}
        for tok in PRINTABLE_TOKENS:
            ch = " " if tok == "space" else tok
            try:
                plan = plan_keystrokes(persona, kb, ch, rng)
                fmap[ch] = int(plan[0].finger_id) if plan else (5 if ch == " " else 3)
            except Exception:
                fmap[ch] = 5 if ch == " " else (9 if ch in ".,'?" else 3)
        tables.append(fmap)

    rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm.,'"]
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
        ch = " " if tok == "space" else tok
        pos = coords.get(ch)
        if pos is None:
            neighbors[idx] = [idx]
            continue
        dists = []
        for ot, oi in TOKEN_TO_PRINTABLE_IDX.items():
            if oi == idx:
                continue
            op = coords.get(" " if ot == "space" else ot)
            if op is not None:
                d = math.hypot(pos[0] - op[0], pos[1] - op[1])
                if d <= 1.85:
                    dists.append((d, oi))
        dists.sort()
        neighbors[idx] = [idx] + [oi for _, oi in dists[:6]]
    return tables, neighbors


class _FastStage2ADataset:
    """Zero-bottleneck NumPy Dataset with full Stage 2A noise curriculum."""

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        style_tables: list[dict[str, int]],
        neighbors: dict[int, list[int]],
        seed: int = 42,
    ) -> None:
        self.pairs = pairs
        self.style_tables = style_tables
        self.neighbors = neighbors
        self.seed = seed

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, Any]:
        import numpy as np

        from research.typeanywhere_v1.dataset import (
            NUM_FINGERS,
            NUM_PRINTABLE_CLASSES,
            TOKEN_TO_PRINTABLE_IDX,
        )
        from research.typeanywhere_v1.word_lm_decoder import build_event_descriptor

        rng = random.Random(self.seed + idx * 1009)
        pre, target = self.pairs[idx]
        fmap = self.style_tables[rng.randrange(len(self.style_tables))]
        space_ov = rng.choice(_NON_THUMB_SPACE) if rng.random() < 0.25 else None

        # Base events from characters
        raw_events: list[tuple[int, int]] = []  # (finger_id, token_idx)
        for ch in target:
            tok = "space" if ch == " " else ch
            tidx = TOKEN_TO_PRINTABLE_IDX.get(tok)
            if tidx is None:
                continue
            # 14% tap drop simulating fast rollover merges
            if rng.random() < 0.14:
                continue
            fid = space_ov if (ch == " " and space_ov is not None) else fmap.get(ch, 5)
            raw_events.append((fid, tidx))
            # 12% phantom tap insertion
            if rng.random() < 0.12:
                pfid = rng.randrange(NUM_FINGERS)
                ptidx = rng.randrange(NUM_PRINTABLE_CLASSES)
                raw_events.append((pfid, ptidx))

        if not raw_events:
            raw_events.append((3, TOKEN_TO_PRINTABLE_IDX["a"]))

        # 8% adjacent tap swap
        for i in range(len(raw_events) - 1):
            if rng.random() < 0.08:
                raw_events[i], raw_events[i + 1] = raw_events[i + 1], raw_events[i]

        key_gate = 0.0 if rng.random() < 0.50 else 1.0
        descs = np.zeros((len(raw_events), 64), dtype=np.float32)

        for k, (fid, tidx) in enumerate(raw_events):
            # Soft finger distribution
            fid_obs = fid
            if rng.random() < 0.08:
                fid_obs = max(0, min(NUM_FINGERS - 1, fid + rng.choice((-1, 1))))
            fp = np.full(NUM_FINGERS, 0.012, dtype=np.float32)
            fp[fid_obs] += 0.85
            fp /= fp.sum()

            ftp = np.full(NUM_FINGERS, 0.02, dtype=np.float32)
            is_phantom = rng.random() < 0.10
            ftp[fid_obs] = rng.uniform(0.18, 0.42) if is_phantom else rng.uniform(0.32, 0.94)

            # Key prior with 25% neighbor shift
            logits_k = np.full(NUM_PRINTABLE_CLASSES, -4.0, dtype=np.float32)
            nbrs = self.neighbors.get(tidx, [tidx])
            if rng.random() < 0.25 and len(nbrs) > 1:
                nb = rng.choice(nbrs[1:])
                logits_k[nb] = rng.uniform(0.8, 2.2)
                logits_k[tidx] = rng.uniform(-0.2, 1.4)
            else:
                logits_k[tidx] = rng.uniform(1.0, 2.8)
                for nb in nbrs[1:]:
                    logits_k[nb] = rng.uniform(-1.5, 0.9)
            temp = rng.uniform(0.6, 1.8)
            logits_k = logits_k / temp
            logits_k -= logits_k.max()
            ek = np.exp(logits_k)
            kp = ek / ek.sum()

            kin = np.zeros(10, dtype=np.float32)
            kin[0:3] = [rng.gauss(0.0, 0.35) for _ in range(3)]
            kin[3:6] = [rng.gauss(0.0, 0.45) for _ in range(3)]
            kin[6:9] = [rng.gauss(0.0, 0.30) for _ in range(3)]
            kin[9] = math.log1p(rng.uniform(0.0, 12.0) / 6.0)

            descs[k] = build_event_descriptor(fp, ftp, kp, kin, key_gate=key_gate, key_temp=1.0)

        prompt = f"context: {pre}" if pre else "type: "
        return prompt, target, descs


@app.function(
    gpu="L40S",
    cpu=16,
    memory=49152,
    timeout=3600,
    volumes={VOL_PATH: vol},
)
def train_and_eval_v2_remote(
    mode: str = "smoke",
    seed: int = 20261221,
    skip_stage1: bool = False,
) -> dict[str, Any]:
    """Train Stage 1 v2 + Stage 2A + Stage 2B, calibrate on val, evaluate blind test."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    sys.path.insert(0, "/app")
    _link_reference_dir()

    from research.typeanywhere_v1.dataset import (
        PrecomputedMotionDataset,
        collate_motion_batch,
        precompute_projected_views,
    )
    from research.typeanywhere_v1.evaluate import (
        compute_cer,
        evaluate_real_hwt_phrases,
        evaluate_v2_split,
        extract_soft_events_from_outputs,
        greedy_ctc_decode,
        match_peaks_and_score,
    )
    from research.typeanywhere_v1.features import FEATURE_DIM
    from research.typeanywhere_v1.motion_model import (
        CausalMotionConformer,
        compute_multitask_loss,
        detect_per_finger_taps,
    )
    from research.typeanywhere_v1.word_lm_decoder import (
        DEFAULT_T5_NAME,
        MotionWordT5,
        load_t5_tokenizer,
    )

    smoke = mode == "smoke"
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(VOL_PATH) / "data_v2" / mode
    run_dir = Path(VOL_PATH) / "runs_v2" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------------
    # Stage 1 v2: Per-Finger CausalMotionConformer (621-dim, 3x aug views)
    # ------------------------------------------------------------------
    s1_t0 = time.time()
    n_views = 1 if smoke else 3
    print(f"[Stage 1 v2] Precomputing {n_views}x train + 1x val views (621-dim)...", flush=True)
    t_pre = time.time()
    train_views = precompute_projected_views(
        data_dir,
        "train",
        views_per_episode=n_views,
        workers=4 if smoke else 16,
        seed=seed,
        reproject=True,
    )
    val_views = precompute_projected_views(
        data_dir,
        "val",
        views_per_episode=1,
        workers=2 if smoke else 8,
        seed=seed + 7777,
        reproject=False,
    )
    print(
        f"[Stage 1 v2] Precomputed {len(train_views)} train + {len(val_views)} val views "
        f"in {time.time() - t_pre:.1f}s",
        flush=True,
    )

    train_ds = PrecomputedMotionDataset(train_views, feat_noise_std=0.03)
    val_ds = PrecomputedMotionDataset(val_views, feat_noise_std=0.0)
    bs_s1 = 8 if smoke else 32
    train_loader = DataLoader(
        train_ds,
        batch_size=bs_s1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_motion_batch,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs_s1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_motion_batch,
        pin_memory=True,
    )

    motion_model = CausalMotionConformer(
        input_dim=FEATURE_DIM,
        d_model=224,
        n_layers=6,
        n_heads=7,
        attn_window=96,
        conv_kernel=9,
        ffn_expansion=3,
        dropout=0.1,
    ).to(device)
    n_params_s1 = sum(p.numel() for p in motion_model.parameters())

    s1_epochs = 2 if smoke else 30
    max_s1_steps = 15 if smoke else 10**9
    opt_s1 = torch.optim.AdamW(motion_model.parameters(), lr=1e-3, weight_decay=1e-2)
    total_steps_s1 = min(max_s1_steps, s1_epochs * max(len(train_loader), 1))
    sched_s1 = _make_warmup_cosine(opt_s1, max(1, int(0.05 * total_steps_s1)), total_steps_s1)

    def _eval_s1() -> tuple[float, float, float, float, float]:
        motion_model.eval()
        loss_sum = 0.0
        nb = 0
        with torch.no_grad():
            for vb in val_loader:
                bv = {k: v.to(device, non_blocking=True) for k, v in vb.items()}
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    out_v = motion_model(bv["features"])
                    _, vm = compute_multitask_loss(out_v, bv)
                loss_sum += vm["loss"]
                nb += 1

        ctc_sum = 0.0
        cached: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        with torch.no_grad():
            for it in val_views:
                x = torch.from_numpy(it["features"].astype(np.float32)).unsqueeze(0).to(device)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    o = motion_model(x)
                ctc_np = o["ctc_logits"][0].float().cpu().numpy()
                ftp = torch.sigmoid(o["finger_tap_logits"][0]).float().cpu().numpy()
                fcp = F.softmax(o["finger_logits"][0].float(), dim=-1).cpu().numpy()
                kl = o["key_logits"][0].float().cpu().numpy()
                ctc_sum += compute_cer(greedy_ctc_decode(ctc_np), it["text"].lower())
                cached.append((ftp, fcp, kl, it["frame_peak"], it["finger_id"]))

        best_f1 = -1.0
        best_thr = 0.30
        best_facc = 0.0
        for thr in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            tp = fp = fn = fok = ftot = 0
            for ftp, fcp, kl, gtp, gtf in cached:
                evs = detect_per_finger_taps(ftp, fcp, kl, threshold=thr, same_finger_min_gap=4)
                a, b, c, d, e = match_peaks_and_score(
                    [ev["frame"] for ev in evs],
                    gtp,
                    [ev["finger_id"] for ev in evs],
                    gtf,
                )
                tp += a
                fp += b
                fn += c
                fok += d
                ftot += e
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
            facc = fok / max(ftot, 1)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
                best_facc = facc
        return loss_sum / max(nb, 1), ctc_sum / max(len(val_views), 1), best_f1, best_thr, best_facc

    s1_best_path = run_dir / "motion_conformer.pt"
    best_score = math.inf
    best_s1_val_loss = math.inf
    optimal_tap_thr = 0.30
    s1_hist: list[dict[str, Any]] = []
    step_s1 = 0

    if skip_stage1 and s1_best_path.exists():
        print(f"[Stage 1 v2] Reusing saved checkpoint at {s1_best_path}", flush=True)
        ckpt_s1 = torch.load(s1_best_path, map_location=device, weights_only=True)
        motion_model.load_state_dict(ckpt_s1["state_dict"])
        best_s1_val_loss = float(ckpt_s1.get("best_val_loss", float("nan")))
        best_score = float(ckpt_s1.get("best_val_score", math.inf))
        optimal_tap_thr = float(ckpt_s1.get("optimal_tap_threshold", 0.35))
        s1_epochs = 0
        s1_hist.append({"reused_checkpoint": str(s1_best_path), "optimal_tap_thr": optimal_tap_thr})

    for ep in range(s1_epochs):
        motion_model.train()
        tr_sum = 0.0
        tr_n = 0
        for batch in train_loader:
            if step_s1 >= max_s1_steps:
                break
            bd = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt_s1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = motion_model(bd["features"])
                loss, m = compute_multitask_loss(out, bd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(motion_model.parameters(), 2.0)
            opt_s1.step()
            sched_s1.step()
            tr_sum += m["loss"]
            tr_n += 1
            step_s1 += 1

        tr_l = tr_sum / max(tr_n, 1)
        do_val = smoke or ((ep + 1) % 5 == 0) or (ep + 1 == s1_epochs)
        if do_val:
            vl, vcer, vf1, vthr, vfacc = _eval_s1()
            sc = vcer + 0.5 * (1.0 - vf1) + 0.5 * (1.0 - vfacc)
            s1_hist.append(
                {
                    "epoch": ep + 1,
                    "train_loss": round(tr_l, 4),
                    "val_loss": round(vl, 4),
                    "val_ctc_cer": round(vcer, 4),
                    "val_tap_f1": round(vf1, 4),
                    "val_tap_thr": round(vthr, 2),
                    "val_finger_acc": round(vfacc, 4),
                    "val_score": round(sc, 4),
                }
            )
            print(
                f"[Stage 1 v2] ep {ep + 1}/{s1_epochs} loss={tr_l:.4f} val_loss={vl:.4f} "
                f"ctc_cer={vcer:.4f} ftap_f1={vf1:.4f}@{vthr:.2f} f_acc={vfacc:.4f}",
                flush=True,
            )
            if sc < best_score:
                best_score = sc
                best_s1_val_loss = vl
                optimal_tap_thr = float(vthr)
                torch.save(
                    {
                        "config": motion_model.config,
                        "state_dict": motion_model.state_dict(),
                        "best_val_loss": best_s1_val_loss,
                        "best_val_score": best_score,
                        "optimal_tap_threshold": optimal_tap_thr,
                    },
                    s1_best_path,
                )
        elif ep == 0 or (ep + 1) % 5 == 1:
            print(f"[Stage 1 v2] ep {ep + 1}/{s1_epochs} loss={tr_l:.4f}", flush=True)
        if step_s1 >= max_s1_steps:
            break

    s1_elapsed = time.time() - s1_t0
    best_s1 = torch.load(s1_best_path, map_location=device, weights_only=True)
    motion_model.load_state_dict(best_s1["state_dict"])
    motion_model.eval()
    vol.commit()

    # ------------------------------------------------------------------
    # Stage 2A: Fast Word-Level Flan-T5-Small Pre-Finetuning
    # ------------------------------------------------------------------
    s2_t0 = time.time()
    tokenizer = load_t5_tokenizer(DEFAULT_T5_NAME)
    tok_dir = run_dir / "tokenizer"
    tokenizer.save_pretrained(str(tok_dir))

    word_lm = MotionWordT5(pretrained_name=DEFAULT_T5_NAME).to(device)
    n_params_s2 = sum(p.numel() for p in word_lm.parameters())

    num_sents = 200 if smoke else 180_000
    sents, lm_stats = _load_wikitext_sentences(
        max_sentences=num_sents,
        min_chars=18,
        max_chars=72,
        min_words=4,
        max_words=14,
        smoke=smoke,
        seed=seed + 11,
    )
    rng_p = random.Random(seed + 17)
    lm_pairs: list[tuple[str, str]] = []
    for s in sents:
        words = s.split()
        if len(words) >= 5 and rng_p.random() < 0.45:
            cut = rng_p.randint(1, min(3, len(words) - 3))
            pre = " ".join(words[:cut])
            tgt = " ".join(words[cut:])
        else:
            pre, tgt = "", s
        lm_pairs.append((pre, tgt))
    print(f"[Stage 2A v2] Built {len(lm_pairs)} pairs ({lm_stats})", flush=True)

    style_tables, neighbors = _build_fast_style_tables(seed + 31)
    s2a_ds = _FastStage2ADataset(lm_pairs, style_tables, neighbors, seed=seed + 41)

    def _collate_t5(items: list[tuple[str, str, np.ndarray]]) -> dict[str, torch.Tensor]:
        prompts = [x[0] for x in items]
        targets = [x[1] for x in items]
        ev_list = [x[2] for x in items]
        enc = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
        )
        lbl = tokenizer(
            targets,
            padding=True,
            truncation=True,
            max_length=36,
            return_tensors="pt",
        )["input_ids"]
        lbl[lbl == tokenizer.pad_token_id] = -100

        bsz = len(ev_list)
        max_m = max(e.shape[0] for e in ev_list)
        ev_t = torch.zeros((bsz, max_m, 64), dtype=torch.float32)
        ev_m = torch.zeros((bsz, max_m), dtype=torch.long)
        for i, e in enumerate(ev_list):
            ev_t[i, : e.shape[0]] = torch.from_numpy(e)
            ev_m[i, : e.shape[0]] = 1
        return {
            "prefix_ids": enc["input_ids"],
            "prefix_mask": enc["attention_mask"],
            "event_features": ev_t,
            "event_mask": ev_m,
            "labels": lbl,
        }

    bs_2a = 16 if smoke else 128
    nw_2a = 0 if smoke else 12
    loader_2a = DataLoader(
        s2a_ds,
        batch_size=bs_2a,
        shuffle=True,
        num_workers=nw_2a,
        collate_fn=_collate_t5,
        pin_memory=True,
        persistent_workers=nw_2a > 0,
        prefetch_factor=4 if nw_2a > 0 else None,
        drop_last=True,
    )

    steps_2a = 15 if smoke else 10_000
    opt_2a = torch.optim.AdamW(word_lm.parameters(), lr=3e-4, weight_decay=1e-2)
    sched_2a = _make_warmup_cosine(opt_2a, 5 if smoke else 500, steps_2a)

    s2_best_path = run_dir / "motion_t5.pt"
    s2a_hist: list[dict[str, Any]] = []
    eval_every_2a = 5 if smoke else 1000
    it_2a = iter(loader_2a)
    run_l = 0.0
    run_n = 0
    word_lm.train()
    for step in range(1, steps_2a + 1):
        try:
            batch = next(it_2a)
        except StopIteration:
            it_2a = iter(loader_2a)
            batch = next(it_2a)
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt_2a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = word_lm(
                b["prefix_ids"],
                b["prefix_mask"],
                b["event_features"],
                b["event_mask"],
                labels=b["labels"],
            )
            loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(word_lm.parameters(), 1.0)
        opt_2a.step()
        sched_2a.step()
        run_l += float(loss.detach().item())
        run_n += 1

        if step % eval_every_2a == 0 or step == steps_2a:
            avg_l = run_l / max(run_n, 1)
            run_l = 0.0
            run_n = 0
            s2a_hist.append({"step": step, "train_loss": round(avg_l, 4)})
            print(f"[Stage 2A v2] step {step}/{steps_2a} train_loss={avg_l:.4f}", flush=True)

    torch.save(
        {
            "pretrained_name": DEFAULT_T5_NAME,
            "t5_config": word_lm.t5.config.to_dict(),
            "state_dict": word_lm.state_dict(),
        },
        s2_best_path,
    )

    # ------------------------------------------------------------------
    # Stage 2B: Adapt MotionWordT5 to frozen Stage 1 v2 soft events
    # ------------------------------------------------------------------
    event_thr = 0.18
    print(f"[Stage 2B v2] Extracting soft events (thr={event_thr}) from train views...", flush=True)
    post_items: list[tuple[str, str, np.ndarray]] = []
    with torch.no_grad():
        for item in train_views:
            if item["kind"] == "idle" or not item["text"].strip():
                continue
            feats = item["features"].astype(np.float32)
            x = torch.from_numpy(feats).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                o = motion_model(x)
            ftp = torch.sigmoid(o["finger_tap_logits"][0]).float().cpu().numpy()
            fcp = F.softmax(o["finger_logits"][0].float(), dim=-1).cpu().numpy()
            kl = o["key_logits"][0].float().cpu().numpy()
            _, descs_fused = extract_soft_events_from_outputs(
                feats,
                ftp,
                fcp,
                kl,
                event_threshold=event_thr,
                same_finger_min_gap=4,
                key_gate=1.0,
                key_temp=1.0,
            )
            if descs_fused.shape[0] == 0:
                continue
            _, descs_pure = extract_soft_events_from_outputs(
                feats,
                ftp,
                fcp,
                kl,
                event_threshold=event_thr,
                same_finger_min_gap=4,
                key_gate=0.0,
                key_temp=1.0,
            )
            # Store both; pick randomly during Stage 2B with 35% key_gate=0 dropout
            post_items.append((item["text"].lower(), descs_fused, descs_pure))
    print(f"[Stage 2B v2] Collected {len(post_items)} train soft-event sequences", flush=True)

    s2b_hist: list[dict[str, Any]] = []
    best_2b_score = math.inf
    if post_items:
        steps_2b = 10 if smoke else 2500
        bs_2b = 8 if smoke else 64
        opt_2b = torch.optim.AdamW(word_lm.parameters(), lr=8e-5, weight_decay=1e-2)
        sched_2b = _make_warmup_cosine(opt_2b, max(1, int(0.05 * steps_2b)), steps_2b)
        eval_every_2b = 5 if smoke else 500
        run_l = 0.0
        run_n = 0
        rng_2b = random.Random(seed + 555)
        word_lm.train()
        for step in range(1, steps_2b + 1):
            batch_list: list[tuple[str, str, np.ndarray]] = []
            for _ in range(bs_2b):
                txt, d_f, d_p = rng_2b.choice(post_items)
                descs = d_p if rng_2b.random() < 0.35 else d_f
                words = txt.split()
                if len(words) >= 4 and rng_2b.random() < 0.45:
                    cut = rng_2b.randint(1, min(2, len(words) - 2))
                    pre = " ".join(words[:cut])
                    tgt = " ".join(words[cut:])
                    ev_cut = max(1, int(descs.shape[0] * (len(pre) / max(len(txt), 1))))
                    descs = descs[ev_cut:] if ev_cut < descs.shape[0] else descs[-1:]
                    prompt = f"context: {pre}"
                else:
                    tgt = txt
                    prompt = "type: "
                batch_list.append((prompt, tgt, descs))

            b = {k: v.to(device, non_blocking=True) for k, v in _collate_t5(batch_list).items()}
            opt_2b.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = word_lm(
                    b["prefix_ids"],
                    b["prefix_mask"],
                    b["event_features"],
                    b["event_mask"],
                    labels=b["labels"],
                ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(word_lm.parameters(), 1.0)
            opt_2b.step()
            sched_2b.step()
            run_l += float(loss.detach().item())
            run_n += 1

            if step % eval_every_2b == 0 or step == steps_2b:
                ev_tmp = evaluate_v2_split(
                    data_dir,
                    "val",
                    motion_model,
                    word_lm,
                    tokenizer,
                    device=device,
                    event_threshold=event_thr,
                    tap_eval_threshold=optimal_tap_thr,
                    lambda_ctc=0.25,
                    max_episodes=10 if smoke else 60,
                )
                md = ev_tmp["models"]["model_d_ghosttype_v2"]
                val_sc = md["cer"] + md["wer"]
                avg_l = run_l / max(run_n, 1)
                run_l = 0.0
                run_n = 0
                s2b_hist.append(
                    {
                        "step": step,
                        "train_loss": round(avg_l, 4),
                        "val_cer": md["cer"],
                        "val_wer": md["wer"],
                        "val_score": round(val_sc, 4),
                    }
                )
                print(
                    f"[Stage 2B v2] step {step}/{steps_2b} loss={avg_l:.4f} "
                    f"val_cer={md['cer']:.4f} val_wer={md['wer']:.4f}",
                    flush=True,
                )
                if val_sc <= best_2b_score:
                    best_2b_score = val_sc
                    torch.save(
                        {
                            "pretrained_name": DEFAULT_T5_NAME,
                            "t5_config": word_lm.t5.config.to_dict(),
                            "state_dict": word_lm.state_dict(),
                            "best_val_score": best_2b_score,
                        },
                        s2_best_path,
                    )
                word_lm.train()

    s2_elapsed = time.time() - s2_t0
    best_s2 = torch.load(s2_best_path, map_location=device, weights_only=True)
    word_lm.load_state_dict(best_s2["state_dict"])
    word_lm.eval()

    # ------------------------------------------------------------------
    # Tune lambda_ctc strictly on val (Model D)
    # ------------------------------------------------------------------
    lam_sweep: dict[str, dict[str, float]] = {}
    optimal_lambda_ctc = 0.25
    best_lam_sc = math.inf
    for lam in (0.0, 0.15, 0.30, 0.50):
        ev = evaluate_v2_split(
            data_dir,
            "val",
            motion_model,
            word_lm,
            tokenizer,
            device=device,
            event_threshold=event_thr,
            tap_eval_threshold=optimal_tap_thr,
            lambda_ctc=lam,
            max_episodes=10 if smoke else 100,
        )
        md = ev["models"]["model_d_ghosttype_v2"]
        sc = md["cer"] + 0.5 * md["wer"]
        lam_sweep[str(lam)] = {"cer": md["cer"], "wer": md["wer"]}
        if sc < best_lam_sc:
            best_lam_sc = sc
            optimal_lambda_ctc = lam
    print(f"[Calibrate v2] optimal_lambda_ctc={optimal_lambda_ctc} sweep={lam_sweep}", flush=True)

    # ------------------------------------------------------------------
    # Full Ablation Evaluation on val and locked blind test
    # ------------------------------------------------------------------
    val_eval = evaluate_v2_split(
        data_dir,
        "val",
        motion_model,
        word_lm,
        tokenizer,
        device=device,
        event_threshold=event_thr,
        tap_eval_threshold=optimal_tap_thr,
        lambda_ctc=optimal_lambda_ctc,
    )
    test_eval = evaluate_v2_split(
        data_dir,
        "test",
        motion_model,
        word_lm,
        tokenizer,
        device=device,
        event_threshold=event_thr,
        tap_eval_threshold=optimal_tap_thr,
        lambda_ctc=optimal_lambda_ctc,
    )

    # Real continuous human How We Type E2E benchmark (Desk View 72°)
    real_hwt_val = evaluate_real_hwt_phrases(
        "106194",
        motion_model,
        word_lm,
        tokenizer,
        device=device,
        elevation_deg=72.0,
        max_phrases=5 if smoke else 25,
        event_threshold=event_thr,
        tap_eval_threshold=optimal_tap_thr,
        lambda_ctc=optimal_lambda_ctc,
    )
    real_hwt_test = evaluate_real_hwt_phrases(
        "173269",
        motion_model,
        word_lm,
        tokenizer,
        device=device,
        elevation_deg=72.0,
        max_phrases=5 if smoke else 25,
        event_threshold=event_thr,
        tap_eval_threshold=optimal_tap_thr,
        lambda_ctc=optimal_lambda_ctc,
    )

    total_elapsed = time.time() - t_start
    est_cost = round(total_elapsed * (1.95 / 3600.0), 4)

    result = {
        "mode": mode,
        "version": "v2",
        "seed": seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": {
            "causal_motion_conformer_v2": n_params_s1,
            "motion_word_t5": n_params_s2,
        },
        "calibration": {
            "optimal_tap_threshold": optimal_tap_thr,
            "event_threshold": event_thr,
            "optimal_key_temp": 1.0,
            "optimal_lambda_ctc": optimal_lambda_ctc,
            "lambda_ctc_sweep_val": lam_sweep,
        },
        "stage1": {
            "epochs": s1_epochs,
            "best_val_loss": round(best_s1_val_loss, 4),
            "best_val_score": round(best_score, 4) if math.isfinite(best_score) else None,
            "elapsed_s": round(s1_elapsed, 2),
            "history": s1_hist,
        },
        "stage2": {
            "lm_stats": lm_stats,
            "phase_2a_steps": steps_2a,
            "phase_2b_sequences": len(post_items),
            "elapsed_s": round(s2_elapsed, 2),
            "history_2a": s2a_hist,
            "history_2b": s2b_hist,
        },
        "eval_val": val_eval,
        "eval_test": test_eval,
        "real_hwt_val": real_hwt_val,
        "real_hwt_test": real_hwt_test,
        "total_elapsed_s": round(total_elapsed, 2),
        "est_gpu_cost_usd": est_cost,
        "run_dir": str(run_dir),
    }

    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "version": "v2",
                "seed": seed,
                "stage1_config": motion_model.config,
                "t5_name": DEFAULT_T5_NAME,
                "params": result["params"],
                "optimal_tap_threshold": optimal_tap_thr,
                "event_threshold": event_thr,
                "optimal_key_temp": 1.0,
                "optimal_lambda_ctc": optimal_lambda_ctc,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    vol.commit()
    return result


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    skip_data: bool = False,
    skip_stage1: bool = False,
    seed: int = 20261221,
) -> None:
    if mode not in ("smoke", "full"):
        raise ValueError("mode must be 'smoke' or 'full'")

    if not skip_data:
        print(f"=== Step 1: Generating v2 {mode} data on Modal (cpu=16) ===", flush=True)
        dres = generate_data_v2_remote.remote(mode=mode, seed=seed)
        print(json.dumps(dres, indent=2), flush=True)

    print(f"=== Step 2: Training & Evaluating v2 ({mode}) on Modal (L40S) ===", flush=True)
    res = train_and_eval_v2_remote.remote(mode=mode, seed=seed, skip_stage1=skip_stage1)

    out_path = Path("outputs") / f"modal_v2_{mode}_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved local summary to {out_path}", flush=True)
    print(
        json.dumps(
            {
                "mode": res["mode"],
                "params": res["params"],
                "calibration": res["calibration"],
                "est_gpu_cost_usd": res["est_gpu_cost_usd"],
                "val_model_d": res["eval_val"]["models"]["model_d_ghosttype_v2"],
                "test_model_d": res["eval_test"]["models"]["model_d_ghosttype_v2"],
                "real_hwt_val": {
                    k: res["real_hwt_val"].get(k)
                    for k in (
                        "num_phrases",
                        "model_a_cer",
                        "model_d_cer",
                        "model_d_wer",
                        "finger_acc",
                    )
                },
                "real_hwt_test": {
                    k: res["real_hwt_test"].get(k)
                    for k in (
                        "num_phrases",
                        "model_a_cer",
                        "model_d_cer",
                        "model_d_wer",
                        "finger_acc",
                    )
                },
            },
            indent=2,
        ),
        flush=True,
    )
    os.environ.get("MODAL_PROFILE")
