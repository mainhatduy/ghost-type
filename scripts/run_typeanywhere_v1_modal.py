"""Modal runner for GhostType Motion-Matching + TypeAnywhere v1 training & evaluation.

Usage (smoke test first — mandatory Gate 1):
    mkdir -p .log
    set -o pipefail
    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uvx --from 'modal==1.6.4' \
      modal run --profile redboyvn1789 scripts/run_typeanywhere_v1_modal.py --mode smoke \
      2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-typeanywhere-smoke.log"

Full run (Gate 2):
    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uvx --from 'modal==1.6.4' \
      modal run --profile redboyvn1789 scripts/run_typeanywhere_v1_modal.py --mode full \
      2>&1 | tee ".log/$(date +%Y%m%d-%H%M%S)-typeanywhere-full.log"
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ghosttype-typeanywhere-v1"
VOLUME_NAME = "ghosttype-research-vol"
VOL_PATH = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=2.0.0",
        "scipy>=1.14.0",
        "torch>=2.4.0",
        "transformers>=4.46.0",
        "datasets>=3.0.0",
    )
    .add_local_dir("research", remote_path="/app/research")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _link_reference_dir() -> None:
    """Point research/typing_motion's expected outputs/reference dir to the Modal Volume."""
    ref_target = Path(VOL_PATH) / "reference"
    local_link = Path("/app/outputs/reference")
    local_link.parent.mkdir(parents=True, exist_ok=True)
    if local_link.is_symlink() or local_link.exists():
        if local_link.resolve() == ref_target.resolve():
            return
        local_link.unlink()
    local_link.symlink_to(ref_target)


@app.function(cpu=16, memory=32768, timeout=1800, volumes={VOL_PATH: vol})
def generate_data_remote(mode: str = "smoke", seed: int = 20261221) -> dict[str, Any]:
    """Generate donor-disjoint train/val/test Motion-Matching episodes on Modal CPU."""
    import sys

    sys.path.insert(0, "/app")
    _link_reference_dir()

    from research.typeanywhere_v1.dataset import build_episode_splits

    smoke = mode == "smoke"
    out_dir = Path(VOL_PATH) / "data" / mode
    t0 = time.time()
    manifest = build_episode_splits(
        out_dir,
        smoke=smoke,
        workers=16,
        seed=seed,
    )
    elapsed = time.time() - t0
    vol.commit()
    return {
        "mode": mode,
        "counts": manifest["counts"],
        "elapsed_s": round(elapsed, 2),
        "data_dir": str(out_dir),
    }


def _build_lm_pairs(
    num_pairs: int,
    *,
    smoke: bool = False,
    seed: int = 20261221,
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Build strictly filtered English (pre_text, target_phrase) pairs from wikitext-103."""
    import random

    from datasets import load_dataset

    from research.typeanywhere_v1.corpus import (
        TRAIN_PHRASES,
        forbidden_fivegrams,
        is_lm_phrase_allowed,
        sanitize_to_vocab,
    )

    blocked_phrases, blocked_fivegrams = forbidden_fivegrams()
    rng = random.Random(seed)
    sentences: list[str] = []

    if smoke:
        # Still exercise the filter with real train phrases for fast smoke tests
        for p in TRAIN_PHRASES:
            s = sanitize_to_vocab(p)
            if is_lm_phrase_allowed(s, blocked_phrases, blocked_fivegrams):
                sentences.append(s)
        stats = {"source_sentences": len(sentences), "filtered_out": 0}
    else:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        sent_split_re = re.compile(r"(?<=[.!?])\s+")
        filtered_out = 0
        for row in ds:
            text = row["text"].strip()
            if not text or text.startswith("="):
                continue
            for raw_sent in sent_split_re.split(text):
                clean = sanitize_to_vocab(raw_sent)
                words = clean.split()
                if not (4 <= len(words) <= 14) or not (18 <= len(clean) <= 72):
                    continue
                if not is_lm_phrase_allowed(clean, blocked_phrases, blocked_fivegrams):
                    filtered_out += 1
                    continue
                sentences.append(clean)
            if len(sentences) >= max(num_pairs * 2, 260_000):
                break
        # Include sanitized train phrases as well
        for p in TRAIN_PHRASES:
            clean = sanitize_to_vocab(p)
            if is_lm_phrase_allowed(clean, blocked_phrases, blocked_fivegrams):
                sentences.append(clean)
        stats = {"source_sentences": len(sentences), "filtered_out": filtered_out}

    rng.shuffle(sentences)
    pairs: list[tuple[str, str]] = []
    idx = 0
    while len(pairs) < num_pairs and sentences:
        target = sentences[idx % len(sentences)]
        idx += 1
        words = target.split()
        # Half empty prefix, half previous-sentence or partial-sentence prefix
        if rng.random() < 0.45:
            pre = ""
        elif rng.random() < 0.5 and idx > 1:
            pre = sentences[(idx - 2) % len(sentences)]
        else:
            split_at = rng.randint(1, max(1, len(words) - 2))
            pre = " ".join(words[:split_at])
            target = " ".join(words[split_at:])
            if len(target) < 4:
                continue
        pairs.append((pre, target))
    stats["num_pairs"] = len(pairs)
    return pairs, stats


def _make_warmup_cosine_scheduler(
    optimizer: Any,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> Any:
    import torch

    warmup = max(int(warmup_steps), 0)
    total = max(int(total_steps), 1)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        prog = float(step - warmup) / float(total - warmup)
        prog = min(max(prog, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@app.function(
    gpu="L40S",
    cpu=16,
    memory=32768,
    timeout=3600,
    volumes={VOL_PATH: vol},
)
def train_and_eval_remote(
    mode: str = "smoke",
    seed: int = 20261221,
    skip_stage1: bool = False,
) -> dict[str, Any]:
    """Train Stage 1 + Phase 2A + Phase 2B, calibrate on val, eval on blind test."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    sys.path.insert(0, "/app")
    _link_reference_dir()

    from research.typeanywhere_v1.contextual_decoder import (
        DEFAULT_BERT_NAME,
        MotionBertForTyping,
        Stage1PosteriorDataset,
        TypingLMDataset,
        collate_typing_lm_batch,
        load_bert_tokenizer,
    )
    from research.typeanywhere_v1.corpus import VAL_PHRASES
    from research.typeanywhere_v1.dataset import (
        PRINTABLE_TOKENS,
        TOKEN_TO_PRINTABLE_IDX,
        PrecomputedMotionDataset,
        collate_motion_batch,
        precompute_projected_views,
    )
    from research.typeanywhere_v1.evaluate import (
        compute_cer,
        detect_tap_peaks,
        evaluate_split,
        greedy_ctc_decode,
        match_peaks_and_score,
    )
    from research.typeanywhere_v1.features import FEATURE_DIM
    from research.typeanywhere_v1.motion_model import (
        CausalMotionConformer,
        compute_multitask_loss,
    )
    from research.typeanywhere_v1.pipeline import key_logits_to_printable_probs

    smoke = mode == "smoke"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(VOL_PATH) / "data" / mode
    run_dir = Path(VOL_PATH) / "runs" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------------
    # Stage 1: CausalMotionConformer (pre-extracted views in RAM)
    # ------------------------------------------------------------------
    s1_t0 = time.time()
    n_views = 1 if smoke else 3
    print(f"[Stage 1] Precomputing {n_views}x train views + 1x val views into RAM...", flush=True)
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
        f"[Stage 1] Precomputed {len(train_views)} train + {len(val_views)} val views "
        f"in {time.time() - t_pre:.1f}s",
        flush=True,
    )

    train_ds = PrecomputedMotionDataset(train_views, feat_noise_std=0.03)
    val_ds = PrecomputedMotionDataset(val_views, feat_noise_std=0.0)

    batch_size_s1 = 8 if smoke else 32
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size_s1,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_motion_batch,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size_s1,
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

    s1_epochs = 2 if smoke else 50
    max_s1_steps = 15 if smoke else 10**9
    opt_s1 = torch.optim.AdamW(motion_model.parameters(), lr=1e-3, weight_decay=1e-2)
    total_steps_s1 = min(max_s1_steps, s1_epochs * max(len(train_loader), 1))
    sched_s1 = _make_warmup_cosine_scheduler(
        opt_s1,
        warmup_steps=max(1, int(0.05 * total_steps_s1)),
        total_steps=total_steps_s1,
    )

    def _eval_stage1_val() -> tuple[float, float, float, float, float]:
        """Return (val_loss, val_ctc_cer, best_f1, best_thr, finger_acc)."""
        motion_model.eval()
        loss_sum = 0.0
        n_b = 0
        with torch.no_grad():
            for vb in val_loader:
                bv = {k: v.to(device, non_blocking=True) for k, v in vb.items()}
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    vout = motion_model(bv["features"])
                    _, vm = compute_multitask_loss(vout, bv)
                loss_sum += vm["loss"]
                n_b += 1

        ctc_cer_sum = 0.0
        cached_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        with torch.no_grad():
            for item in val_views:
                x = torch.from_numpy(item["features"].astype(np.float32)).unsqueeze(0).to(device)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    out_v = motion_model(x)
                ctc_np = out_v["ctc_logits"][0].float().cpu().numpy()
                tap_p = torch.sigmoid(out_v["tap_logits"][0]).float().cpu().numpy()
                f_probs = F.softmax(out_v["finger_logits"][0].float(), dim=-1).cpu().numpy()
                ctc_cer_sum += compute_cer(greedy_ctc_decode(ctc_np), item["text"].lower())
                cached_preds.append((tap_p, f_probs, item["frame_peak"], item["finger_id"]))

        val_ctc_cer = ctc_cer_sum / max(len(val_views), 1)
        thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
        best_f1 = -1.0
        best_thr = 0.50
        best_facc = 0.0
        for thr in thresholds:
            tp = fp = fn = fok = ftot = 0
            for tap_p, f_probs, gt_p, gt_f in cached_preds:
                pks = detect_tap_peaks(tap_p, threshold=thr, min_gap=5)
                pf = [int(np.argmax(f_probs[p])) for p in pks]
                a, b, c, d, e = match_peaks_and_score(pks, gt_p, pf, gt_f)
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
        return loss_sum / max(n_b, 1), val_ctc_cer, best_f1, best_thr, best_facc

    s1_history: list[dict[str, Any]] = []
    best_s1_score = math.inf
    best_s1_val_loss = math.inf
    optimal_tap_threshold = 0.50
    s1_best_path = run_dir / "motion_conformer.pt"
    step_s1 = 0

    if skip_stage1 and s1_best_path.exists():
        print(f"[Stage 1] Reusing existing checkpoint at {s1_best_path}", flush=True)
        ckpt_s1 = torch.load(s1_best_path, map_location=device, weights_only=True)
        motion_model.load_state_dict(ckpt_s1["state_dict"])
        best_s1_val_loss = float(ckpt_s1.get("best_val_loss", float("nan")))
        optimal_tap_threshold = float(ckpt_s1.get("optimal_tap_threshold", 0.50))
        s1_epochs = 0
        s1_history.append({"reused_checkpoint": str(s1_best_path)})
    else:
        for epoch in range(s1_epochs):
            motion_model.train()
            tr_loss_sum = 0.0
            tr_steps = 0
            for batch in train_loader:
                if step_s1 >= max_s1_steps:
                    break
                b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                opt_s1.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    out = motion_model(b_dev["features"])
                    loss, m = compute_multitask_loss(out, b_dev)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(motion_model.parameters(), 2.0)
                opt_s1.step()
                sched_s1.step()
                tr_loss_sum += m["loss"]
                tr_steps += 1
                step_s1 += 1

            tr_loss = tr_loss_sum / max(tr_steps, 1)
            do_val = smoke or ((epoch + 1) % 5 == 0) or (epoch + 1 == s1_epochs)
            if do_val:
                v_loss, v_cer, v_f1, v_thr, v_facc = _eval_stage1_val()
                val_score = v_cer + 0.5 * (1.0 - v_f1) + 0.5 * (1.0 - v_facc)
                s1_history.append(
                    {
                        "epoch": epoch + 1,
                        "train_loss": round(tr_loss, 4),
                        "val_loss": round(v_loss, 4),
                        "val_ctc_cer": round(v_cer, 4),
                        "val_tap_f1": round(v_f1, 4),
                        "val_tap_thr": round(v_thr, 2),
                        "val_finger_acc": round(v_facc, 4),
                        "val_score": round(val_score, 4),
                        "lr": round(sched_s1.get_last_lr()[0], 6),
                    }
                )
                print(
                    f"[Stage 1] ep {epoch + 1}/{s1_epochs} loss={tr_loss:.4f} "
                    f"val_loss={v_loss:.4f} ctc_cer={v_cer:.4f} "
                    f"tap_f1={v_f1:.4f}@{v_thr:.2f} f_acc={v_facc:.4f} score={val_score:.4f}",
                    flush=True,
                )
                if val_score < best_s1_score:
                    best_s1_score = val_score
                    best_s1_val_loss = v_loss
                    optimal_tap_threshold = float(v_thr)
                    torch.save(
                        {
                            "config": motion_model.config,
                            "state_dict": motion_model.state_dict(),
                            "best_val_loss": best_s1_val_loss,
                            "best_val_score": best_s1_score,
                            "optimal_tap_threshold": optimal_tap_threshold,
                        },
                        s1_best_path,
                    )
            elif (epoch + 1) % 5 == 1 or epoch == 0:
                print(
                    f"[Stage 1] ep {epoch + 1}/{s1_epochs} loss={tr_loss:.4f} "
                    f"lr={sched_s1.get_last_lr()[0]:.6f}",
                    flush=True,
                )
            if step_s1 >= max_s1_steps:
                break

    s1_elapsed = time.time() - s1_t0
    best_s1 = torch.load(s1_best_path, map_location=device, weights_only=True)
    motion_model.load_state_dict(best_s1["state_dict"])
    motion_model.eval()
    vol.commit()

    # ------------------------------------------------------------------
    # Stage 2A: Corpus pre-finetuning (key_gate=0.0 50%, temp-smoothed 50%)
    # ------------------------------------------------------------------
    s2_t0 = time.time()
    tokenizer = load_bert_tokenizer(DEFAULT_BERT_NAME)
    tok_dir = run_dir / "tokenizer"
    tokenizer.save_pretrained(str(tok_dir))

    bert_model = MotionBertForTyping(pretrained_name=DEFAULT_BERT_NAME).to(device)
    n_params_s2 = sum(p.numel() for p in bert_model.parameters())

    num_lm_pairs = 512 if smoke else 150_000
    lm_pairs, lm_stats = _build_lm_pairs(num_lm_pairs, smoke=smoke, seed=seed)
    print(f"[Stage 2A] LM pairs built: {lm_stats}", flush=True)

    lm_ds = TypingLMDataset(
        lm_pairs,
        tokenizer=tokenizer,
        key_dropout_prob=0.50,
        finger_noise_prob=0.08,
        non_thumb_space_prob=0.20,
        seed=seed + 123,
    )
    batch_size_2a = 16 if smoke else 128
    lm_loader = DataLoader(
        lm_ds,
        batch_size=batch_size_2a,
        shuffle=True,
        num_workers=0 if smoke else 4,
        collate_fn=collate_typing_lm_batch,
        drop_last=True,
    )

    val_phrases = list(VAL_PHRASES[: (10 if smoke else len(VAL_PHRASES))])
    val_lm_ds = TypingLMDataset(
        [("", p.lower()) for p in val_phrases],
        tokenizer=tokenizer,
        key_dropout_prob=0.0,
        finger_noise_prob=0.05,
        non_thumb_space_prob=0.20,
        seed=seed + 777,
    )
    val_lm_items = [val_lm_ds[i] for i in range(len(val_lm_ds))]
    val_lm_batch = {k: v.to(device) for k, v in collate_typing_lm_batch(val_lm_items).items()}

    def _eval_s2_val() -> tuple[float, float, float]:
        bert_model.eval()
        with (
            torch.no_grad(),
            torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            # Pure finger-ID accuracy (key_gate = 0.0)
            logits_pure = bert_model(
                val_lm_batch["prefix_ids"],
                val_lm_batch["prefix_mask"],
                val_lm_batch["finger_probs"],
                val_lm_batch["log_key_probs"],
                val_lm_batch["tap_mask"],
                key_gate=0.0,
            )
            # Fused accuracy (key_gate = 1.0)
            logits_fused = bert_model(
                val_lm_batch["prefix_ids"],
                val_lm_batch["prefix_mask"],
                val_lm_batch["finger_probs"],
                val_lm_batch["log_key_probs"],
                val_lm_batch["tap_mask"],
                key_gate=1.0,
            )
            y = val_lm_batch["target_ids"]
            valid = y != -100
            vloss = float(
                F.cross_entropy(
                    logits_fused.reshape(-1, logits_fused.shape[-1]).float(),
                    y.reshape(-1),
                    ignore_index=-100,
                ).item()
            )
            pure_acc = float((logits_pure.argmax(dim=-1)[valid] == y[valid]).float().mean().item())
            fused_acc = float(
                (logits_fused.argmax(dim=-1)[valid] == y[valid]).float().mean().item()
            )
        return vloss, pure_acc, fused_acc

    total_steps_2a = 15 if smoke else 10_000
    opt_2a = torch.optim.AdamW(bert_model.parameters(), lr=2.5e-4, weight_decay=1e-2)
    sched_2a = _make_warmup_cosine_scheduler(
        opt_2a,
        warmup_steps=5 if smoke else 500,
        total_steps=total_steps_2a,
    )

    s2_best_path = run_dir / "motion_bert.pt"
    best_2a_score = -1.0
    best_s2_val = math.inf
    s2a_history: list[dict[str, Any]] = []
    eval_every_2a = 5 if smoke else 1000

    lm_iter = iter(lm_loader)
    running_loss = 0.0
    running_n = 0
    bert_model.train()
    for step in range(1, total_steps_2a + 1):
        try:
            batch = next(lm_iter)
        except StopIteration:
            lm_iter = iter(lm_loader)
            batch = next(lm_iter)
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt_2a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = bert_model(
                b["prefix_ids"],
                b["prefix_mask"],
                b["finger_probs"],
                b["log_key_probs"],
                b["tap_mask"],
                key_gate=b["key_gate"],
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                b["target_ids"].reshape(-1),
                ignore_index=-100,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bert_model.parameters(), 1.0)
        opt_2a.step()
        sched_2a.step()
        running_loss += float(loss.detach().item())
        running_n += 1

        if step % eval_every_2a == 0 or step == total_steps_2a:
            vloss, pure_acc, fused_acc = _eval_s2_val()
            tr_l = running_loss / max(running_n, 1)
            running_loss = 0.0
            running_n = 0
            s2a_history.append(
                {
                    "step": step,
                    "train_loss": round(tr_l, 4),
                    "val_loss": round(vloss, 4),
                    "val_pure_finger_acc": round(pure_acc, 4),
                    "val_fused_acc": round(fused_acc, 4),
                    "lr": round(sched_2a.get_last_lr()[0], 6),
                }
            )
            print(
                f"[Stage 2A] step {step}/{total_steps_2a} loss={tr_l:.4f} "
                f"val_loss={vloss:.4f} pure_acc={pure_acc:.4f} fused_acc={fused_acc:.4f}",
                flush=True,
            )
            score = 0.5 * (pure_acc + fused_acc)
            if score > best_2a_score:
                best_2a_score = score
                best_s2_val = vloss
                torch.save(
                    {
                        "pretrained_name": DEFAULT_BERT_NAME,
                        "bert_config": bert_model.bert.config.to_dict(),
                        "state_dict": bert_model.state_dict(),
                        "best_val_loss": best_s2_val,
                    },
                    s2_best_path,
                )
            bert_model.train()

    # Reload best Phase 2A checkpoint before Phase 2B adaptation
    best_2a = torch.load(s2_best_path, map_location=device, weights_only=True)
    bert_model.load_state_dict(best_2a["state_dict"])

    # ------------------------------------------------------------------
    # Stage 2B: Adapt to frozen Stage 1 posteriors on non-idle TRAIN views
    # ------------------------------------------------------------------
    print("[Stage 2B] Extracting frozen Stage 1 posteriors on train views...", flush=True)
    motion_model.eval()
    post_samples: list[dict[str, Any]] = []
    # Keep printable key indices (exclude backspace)
    printable_idx_set = set(PRINTABLE_TOKENS)
    from research.sim_v1.keyboard import VOCAB_TOKENS

    with torch.no_grad():
        for item in train_views:
            if item["kind"] == "idle" or len(item["frame_peak"]) == 0:
                continue
            x = torch.from_numpy(item["features"].astype(np.float32)).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_t = motion_model(x)
            fp_all = F.softmax(out_t["finger_logits"][0].float(), dim=-1).cpu().numpy()
            kl_all = out_t["key_logits"][0].float().cpu().numpy()

            peaks = item["frame_peak"]
            tok_idxs = item["token_idx"]
            fps_sel: list[np.ndarray] = []
            kps_sel: list[np.ndarray] = []
            tgts_sel: list[int] = []
            t_len = fp_all.shape[0]
            for pk, tidx in zip(peaks, tok_idxs, strict=True):
                pk_i = int(pk)
                if not (0 <= pk_i < t_len):
                    continue
                tok = VOCAB_TOKENS[int(tidx)]
                if tok not in printable_idx_set:
                    continue
                fps_sel.append(fp_all[pk_i])
                kps_sel.append(key_logits_to_printable_probs(kl_all[pk_i]))
                tgts_sel.append(TOKEN_TO_PRINTABLE_IDX[tok])
            if fps_sel:
                post_samples.append(
                    {
                        "pre_text": "",
                        "finger_probs": np.stack(fps_sel, axis=0),
                        "key_probs": np.stack(kps_sel, axis=0),
                        "target_ids": np.array(tgts_sel, dtype=np.int64),
                    }
                )
    print(f"[Stage 2B] Collected {len(post_samples)} train posterior sequences", flush=True)

    s2b_history: list[dict[str, Any]] = []
    if post_samples:
        post_ds = Stage1PosteriorDataset(
            post_samples,
            tokenizer=tokenizer,
            key_dropout_prob=0.30,
            seed=seed + 555,
        )
        bs_2b = 8 if smoke else 64
        post_loader = DataLoader(
            post_ds,
            batch_size=bs_2b,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_typing_lm_batch,
        )
        steps_2b = 10 if smoke else 1500
        opt_2b = torch.optim.AdamW(bert_model.parameters(), lr=5e-5, weight_decay=1e-2)
        sched_2b = _make_warmup_cosine_scheduler(
            opt_2b, warmup_steps=max(1, int(0.05 * steps_2b)), total_steps=steps_2b
        )
        best_2b_cer = math.inf
        post_iter = iter(post_loader)
        eval_every_2b = 5 if smoke else 300
        run_l = 0.0
        run_n = 0
        bert_model.train()
        for step in range(1, steps_2b + 1):
            try:
                batch = next(post_iter)
            except StopIteration:
                post_iter = iter(post_loader)
                batch = next(post_iter)
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt_2b.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = bert_model(
                    b["prefix_ids"],
                    b["prefix_mask"],
                    b["finger_probs"],
                    b["log_key_probs"],
                    b["tap_mask"],
                    key_gate=b["key_gate"],
                )
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    b["target_ids"].reshape(-1),
                    ignore_index=-100,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bert_model.parameters(), 1.0)
            opt_2b.step()
            sched_2b.step()
            run_l += float(loss.detach().item())
            run_n += 1

            if step % eval_every_2b == 0 or step == steps_2b:
                val_tmp = evaluate_split(
                    data_dir,
                    "val",
                    motion_model,
                    bert_model,
                    tokenizer,
                    device=device,
                    tap_threshold=optimal_tap_threshold,
                    prior_alpha=0.20,
                    min_gap=5,
                )
                val_c_cer = val_tmp["models"]["model_c_ghosttype"]["cer"]
                tr_l = run_l / max(run_n, 1)
                run_l = 0.0
                run_n = 0
                s2b_history.append(
                    {
                        "step": step,
                        "train_loss": round(tr_l, 4),
                        "val_model_c_cer": val_c_cer,
                    }
                )
                print(
                    f"[Stage 2B] step {step}/{steps_2b} loss={tr_l:.4f} "
                    f"val_model_c_cer={val_c_cer:.4f}",
                    flush=True,
                )
                if val_c_cer <= best_2b_cer:
                    best_2b_cer = val_c_cer
                    torch.save(
                        {
                            "pretrained_name": DEFAULT_BERT_NAME,
                            "bert_config": bert_model.bert.config.to_dict(),
                            "state_dict": bert_model.state_dict(),
                            "best_val_loss": best_s2_val,
                            "best_val_model_c_cer": best_2b_cer,
                        },
                        s2_best_path,
                    )
                bert_model.train()

    s2_elapsed = time.time() - s2_t0
    best_s2 = torch.load(s2_best_path, map_location=device, weights_only=True)
    bert_model.load_state_dict(best_s2["state_dict"])
    bert_model.eval()

    # ------------------------------------------------------------------
    # Tune optimal_prior_alpha strictly on val
    # ------------------------------------------------------------------
    alpha_sweep: dict[str, float] = {}
    optimal_prior_alpha = 0.20
    best_alpha_cer = math.inf
    for alpha in (0.0, 0.15, 0.30, 0.45):
        ev = evaluate_split(
            data_dir,
            "val",
            motion_model,
            bert_model,
            tokenizer,
            device=device,
            tap_threshold=optimal_tap_threshold,
            prior_alpha=alpha,
            min_gap=5,
        )
        c_cer = float(ev["models"]["model_c_ghosttype"]["cer"])
        alpha_sweep[str(alpha)] = c_cer
        if c_cer < best_alpha_cer:
            best_alpha_cer = c_cer
            optimal_prior_alpha = alpha
    print(
        f"[Calibrate] optimal_tap_threshold={optimal_tap_threshold} "
        f"optimal_prior_alpha={optimal_prior_alpha} sweep={alpha_sweep}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Final Evaluation on val and locked blind test
    # ------------------------------------------------------------------
    val_eval = evaluate_split(
        data_dir,
        "val",
        motion_model,
        bert_model,
        tokenizer,
        device=device,
        tap_threshold=optimal_tap_threshold,
        prior_alpha=optimal_prior_alpha,
        min_gap=5,
    )
    test_eval = evaluate_split(
        data_dir,
        "test",
        motion_model,
        bert_model,
        tokenizer,
        device=device,
        tap_threshold=optimal_tap_threshold,
        prior_alpha=optimal_prior_alpha,
        min_gap=5,
    )

    total_elapsed = time.time() - t_start
    est_gpu_cost = round(total_elapsed * (1.95 / 3600.0), 4)

    result = {
        "mode": mode,
        "version": "v1.1",
        "seed": seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": {
            "causal_motion_conformer": n_params_s1,
            "motion_bert_for_typing": n_params_s2,
        },
        "calibration": {
            "optimal_tap_threshold": optimal_tap_threshold,
            "optimal_prior_alpha": optimal_prior_alpha,
            "prior_alpha_sweep_val_cer": alpha_sweep,
        },
        "stage1": {
            "views_per_episode": n_views,
            "epochs": s1_epochs,
            "steps": step_s1,
            "best_val_loss": round(best_s1_val_loss, 4),
            "best_val_score": round(best_s1_score, 4) if math.isfinite(best_s1_score) else None,
            "elapsed_s": round(s1_elapsed, 2),
            "history": s1_history,
        },
        "stage2": {
            "lm_stats": lm_stats,
            "phase_2a_steps": total_steps_2a,
            "phase_2b_sequences": len(post_samples),
            "best_val_loss": round(best_s2_val, 4),
            "elapsed_s": round(s2_elapsed, 2),
            "history_2a": s2a_history,
            "history_2b": s2b_history,
        },
        "eval_val": val_eval,
        "eval_test": test_eval,
        "total_elapsed_s": round(total_elapsed, 2),
        "est_gpu_cost_usd": est_gpu_cost,
        "run_dir": str(run_dir),
    }

    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "version": "v1.1",
                "seed": seed,
                "stage1_config": motion_model.config,
                "bert_name": DEFAULT_BERT_NAME,
                "params": result["params"],
                "optimal_tap_threshold": optimal_tap_threshold,
                "optimal_prior_alpha": optimal_prior_alpha,
                "best_s1_val_loss": result["stage1"]["best_val_loss"],
                "best_s2_val_loss": result["stage2"]["best_val_loss"],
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
        print(f"=== Step 1: Generating {mode} data on Modal (cpu=16) ===", flush=True)
        data_res = generate_data_remote.remote(mode=mode, seed=seed)
        print(json.dumps(data_res, indent=2), flush=True)

    print(f"=== Step 2: Training & Evaluating ({mode}) on Modal (L40S) ===", flush=True)
    train_res = train_and_eval_remote.remote(mode=mode, seed=seed, skip_stage1=skip_stage1)

    out_path = Path("outputs") / f"modal_{mode}_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(train_res, indent=2), encoding="utf-8")
    print(f"Saved local summary to {out_path}", flush=True)
    print(
        json.dumps(
            {
                "mode": train_res["mode"],
                "params": train_res["params"],
                "stage1_best_val": train_res["stage1"]["best_val_loss"],
                "stage2_best_val": train_res["stage2"]["best_val_loss"],
                "est_gpu_cost_usd": train_res["est_gpu_cost_usd"],
                "val_ghosttype": train_res["eval_val"]["models"]["model_c_ghosttype"],
                "test_ghosttype": train_res["eval_test"]["models"]["model_c_ghosttype"],
            },
            indent=2,
        ),
        flush=True,
    )
    os.environ.get("MODAL_PROFILE")
