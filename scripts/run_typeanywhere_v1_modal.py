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


def _simulate_style_priors(
    target: str,
    style_idx: int,
    rng: Any,
    key_dropout_prob: float = 0.35,
) -> tuple[Any, Any, Any]:
    """Map target string to noisy (finger_probs, log_key_probs, target_ids) for a typing style."""
    import numpy as np

    from research.sim_v1.keyboard import VirtualKeyboard, char_to_token, neighboring_keys
    from research.sim_v1.persona import STYLE_BUCKETS, plan_keystrokes, sample_persona
    from research.typeanywhere_v1.contextual_decoder import UNIFORM_LOG_KEY_PROB
    from research.typeanywhere_v1.dataset import (
        NUM_FINGERS,
        NUM_PRINTABLE_CLASSES,
        TOKEN_TO_PRINTABLE_IDX,
    )

    m_len = len(target)
    style = STYLE_BUCKETS[style_idx % len(STYLE_BUCKETS)]
    # Fast per-character finger assignment from QWERTY column using persona home mapping
    # Full TypingPersona planner used deterministically for realistic finger distributions.
    persona_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    try:
        persona = sample_persona(
            f"lm_{style_idx}_{int(rng.integers(0, 9999))}",
            persona_rng,
            style_bucket=style,
        )
        # Disable typo insertion so target length stays 1:1 with taps
        object.__setattr__(persona, "typo_prob", 0.0)
        kb = VirtualKeyboard(persona.keyboard_transform)
        plan = plan_keystrokes(persona, kb, target, persona_rng)
        fingers = [k.finger_id for k in plan[:m_len]]
        if len(fingers) < m_len:
            fingers.extend([3] * (m_len - len(fingers)))
    except Exception:
        fingers = [int(rng.integers(0, NUM_FINGERS)) for _ in range(m_len)]

    fp = np.zeros((m_len, NUM_FINGERS), dtype=np.float32)
    lkp = np.full((m_len, NUM_PRINTABLE_CLASSES), UNIFORM_LOG_KEY_PROB, dtype=np.float32)
    y = np.zeros(m_len, dtype=np.int64)

    drop_keys = float(rng.random()) < key_dropout_prob
    for k, ch in enumerate(target):
        tok = char_to_token(ch)
        y_idx = TOKEN_TO_PRINTABLE_IDX[tok]
        y[k] = y_idx

        fid = fingers[k]
        # Realistic noisy finger distribution (occasionally confuse adjacent finger)
        p_correct = float(rng.uniform(0.72, 0.96))
        fp[k, :] = (1.0 - p_correct) / max(NUM_FINGERS - 1, 1)
        fp[k, fid] = p_correct
        if float(rng.random()) < 0.10:
            adj = min(max(fid + int(rng.choice([-1, 1])), 0), NUM_FINGERS - 1)
            fp[k, fid] *= 0.55
            fp[k, adj] += p_correct * 0.45
        fp[k] /= fp[k].sum()

        if not drop_keys:
            kp = np.full(NUM_PRINTABLE_CLASSES, 0.002, dtype=np.float32)
            # With prob ~0.78 peak at true key, else neighboring key
            if float(rng.random()) < 0.78:
                kp[y_idx] = float(rng.uniform(0.45, 0.92))
            else:
                nb = neighboring_keys(tok, rng)
                nb_idx = TOKEN_TO_PRINTABLE_IDX.get(nb, y_idx)
                kp[nb_idx] = float(rng.uniform(0.35, 0.75))
                kp[y_idx] = float(rng.uniform(0.15, 0.35))
            kp /= kp.sum()
            lkp[k] = np.log(np.clip(kp, 1e-6, 1.0))

    return fp, lkp, y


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
    """Train Stage 1 + Stage 2, evaluate on val and blind test, save checkpoints."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    sys.path.insert(0, "/app")
    _link_reference_dir()

    from research.sim_v1.persona import STYLE_BUCKETS
    from research.typeanywhere_v1.contextual_decoder import (
        DEFAULT_BERT_NAME,
        MotionBertForTyping,
        build_prefix_ids,
        load_bert_tokenizer,
    )
    from research.typeanywhere_v1.corpus import VAL_PHRASES
    from research.typeanywhere_v1.dataset import (
        MotionTypingDataset,
        collate_motion_batch,
    )
    from research.typeanywhere_v1.evaluate import evaluate_split
    from research.typeanywhere_v1.motion_model import (
        CausalMotionConformer,
        compute_multitask_loss,
    )

    smoke = mode == "smoke"
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(VOL_PATH) / "data" / mode
    run_dir = Path(VOL_PATH) / "runs" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------------
    # Stage 1: CausalMotionConformer
    # ------------------------------------------------------------------
    s1_t0 = time.time()
    train_ds = MotionTypingDataset(data_dir, "train", reproject=True, seed=seed)
    val_ds = MotionTypingDataset(data_dir, "val", reproject=False, seed=seed)

    batch_size_s1 = 4 if smoke else 24
    num_workers = 0 if smoke else 12
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size_s1,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_motion_batch,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size_s1,
        shuffle=False,
        num_workers=0 if smoke else 4,
        collate_fn=collate_motion_batch,
        pin_memory=True,
        persistent_workers=not smoke,
    )

    motion_model = CausalMotionConformer(
        d_model=192,
        n_layers=5,
        n_heads=6,
        attn_window=96,
        conv_kernel=7,
        ffn_expansion=3,
        dropout=0.1,
    ).to(device)
    n_params_s1 = sum(p.numel() for p in motion_model.parameters())

    s1_epochs = 2 if smoke else 12
    max_s1_steps = 15 if smoke else 10**9
    opt_s1 = torch.optim.AdamW(motion_model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    total_steps_s1 = min(max_s1_steps, s1_epochs * max(len(train_loader), 1))
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_s1,
        T_max=max(total_steps_s1, 1),
        eta_min=5e-5,
    )

    s1_history: list[dict[str, Any]] = []
    best_s1_val = math.inf
    s1_best_path = run_dir / "motion_conformer.pt"
    step_s1 = 0

    if skip_stage1 and s1_best_path.exists():
        print(f"[Stage 1] Reusing existing checkpoint at {s1_best_path}", flush=True)
        ckpt_s1 = torch.load(s1_best_path, map_location=device, weights_only=True)
        motion_model.load_state_dict(ckpt_s1["state_dict"])
        best_s1_val = float(ckpt_s1.get("best_val_loss", float("nan")))
        s1_epochs = 0
        s1_history.append({"reused_checkpoint": str(s1_best_path), "best_val_loss": best_s1_val})
    else:
        for epoch in range(s1_epochs):
            train_ds.seed = seed + epoch * 100003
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

            # Validate Stage 1
            motion_model.eval()
            val_loss_sum = 0.0
            val_steps = 0
            with torch.no_grad():
                for batch in val_loader:
                    b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    with torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        out = motion_model(b_dev["features"])
                        _, vm = compute_multitask_loss(out, b_dev)
                    val_loss_sum += vm["loss"]
                    val_steps += 1

            tr_loss = tr_loss_sum / max(tr_steps, 1)
            val_loss = val_loss_sum / max(val_steps, 1)
            s1_history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(tr_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "lr": round(sched_s1.get_last_lr()[0], 6),
                }
            )
            print(
                f"[Stage 1] epoch {epoch + 1}/{s1_epochs} "
                f"train_loss={tr_loss:.4f} val_loss={val_loss:.4f}",
                flush=True,
            )
            if val_loss < best_s1_val:
                best_s1_val = val_loss
                torch.save(
                    {
                        "config": motion_model.config,
                        "state_dict": motion_model.state_dict(),
                        "best_val_loss": best_s1_val,
                    },
                    s1_best_path,
                )
            if step_s1 >= max_s1_steps:
                break

    s1_elapsed = time.time() - s1_t0
    # Reload best Stage 1 checkpoint
    best_s1 = torch.load(s1_best_path, map_location=device, weights_only=True)
    motion_model.load_state_dict(best_s1["state_dict"])
    motion_model.eval()
    vol.commit()

    # ------------------------------------------------------------------
    # Stage 2: MotionBertForTyping (TypeAnywhere CHI 2022)
    # ------------------------------------------------------------------
    s2_t0 = time.time()
    tokenizer = load_bert_tokenizer(DEFAULT_BERT_NAME)
    tok_dir = run_dir / "tokenizer"
    tokenizer.save_pretrained(str(tok_dir))

    bert_model = MotionBertForTyping(pretrained_name=DEFAULT_BERT_NAME).to(device)
    n_params_s2 = sum(p.numel() for p in bert_model.parameters())

    num_lm_pairs = 240 if smoke else 120_000
    lm_pairs, lm_stats = _build_lm_pairs(num_lm_pairs, smoke=smoke, seed=seed)
    print(f"[Stage 2] LM pairs built: {lm_stats}", flush=True)

    # Pre-build small validation set from VAL_PHRASES (no test leakage!)
    val_rng = np.random.default_rng(seed + 777)
    s2_val_examples: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]] = []
    for i, phrase in enumerate(VAL_PHRASES[: (10 if smoke else len(VAL_PHRASES))]):
        pre = ""
        target = phrase.lower()
        p_ids = build_prefix_ids(tokenizer, pre)
        fp, lkp, y = _simulate_style_priors(target, i % len(STYLE_BUCKETS), val_rng, 0.0)
        s2_val_examples.append((p_ids, fp, lkp, y))

    def _collate_s2(items: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]]) -> dict:
        bsz = len(items)
        max_p = max(len(x[0]) for x in items)
        max_m = max(x[1].shape[0] for x in items)
        p_ids = torch.zeros((bsz, max_p), dtype=torch.long)
        p_mask = torch.zeros((bsz, max_p), dtype=torch.long)
        fp = torch.zeros((bsz, max_m, 10), dtype=torch.float32)
        lkp = torch.zeros((bsz, max_m, 33), dtype=torch.float32)
        t_mask = torch.zeros((bsz, max_m), dtype=torch.long)
        y = torch.full((bsz, max_m), -100, dtype=torch.long)
        for i, (pi, fpi, lkpi, yi) in enumerate(items):
            lp = len(pi)
            lm = fpi.shape[0]
            p_ids[i, :lp] = torch.tensor(pi, dtype=torch.long)
            p_mask[i, :lp] = 1
            fp[i, :lm] = torch.from_numpy(fpi)
            lkp[i, :lm] = torch.from_numpy(lkpi)
            t_mask[i, :lm] = 1
            y[i, :lm] = torch.from_numpy(yi)
        return {
            "prefix_ids": p_ids.to(device),
            "prefix_mask": p_mask.to(device),
            "finger_probs": fp.to(device),
            "log_key_probs": lkp.to(device),
            "tap_mask": t_mask.to(device),
            "targets": y.to(device),
        }

    batch_size_s2 = 8 if smoke else 64
    total_steps_s2 = 15 if smoke else max(num_lm_pairs // batch_size_s2, 1)
    opt_s2 = torch.optim.AdamW(bert_model.parameters(), lr=5e-5, weight_decay=1e-2)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_s2,
        T_max=max(total_steps_s2, 1),
        eta_min=5e-6,
    )

    train_rng_s2 = np.random.default_rng(seed + 123)
    s2_best_path = run_dir / "motion_bert.pt"
    best_s2_val = math.inf
    s2_history: list[dict[str, Any]] = []
    pair_cursor = 0
    eval_every = 5 if smoke else 250

    bert_model.train()
    running_loss = 0.0
    running_n = 0
    for step in range(1, total_steps_s2 + 1):
        batch_items: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(batch_size_s2):
            pre, target = lm_pairs[pair_cursor % len(lm_pairs)]
            pair_cursor += 1
            p_ids = build_prefix_ids(tokenizer, pre)
            style_i = int(train_rng_s2.integers(0, len(STYLE_BUCKETS)))
            fp, lkp, y = _simulate_style_priors(target, style_i, train_rng_s2, 0.35)
            batch_items.append((p_ids, fp, lkp, y))

        b = _collate_s2(batch_items)
        opt_s2.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = bert_model(
                b["prefix_ids"],
                b["prefix_mask"],
                b["finger_probs"],
                b["log_key_probs"],
                b["tap_mask"],
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                b["targets"].reshape(-1),
                ignore_index=-100,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bert_model.parameters(), 1.0)
        opt_s2.step()
        sched_s2.step()
        running_loss += float(loss.detach().item())
        running_n += 1

        if step % eval_every == 0 or step == total_steps_s2:
            bert_model.eval()
            vb = _collate_s2(s2_val_examples)
            with (
                torch.no_grad(),
                torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                vlogits = bert_model(
                    vb["prefix_ids"],
                    vb["prefix_mask"],
                    vb["finger_probs"],
                    vb["log_key_probs"],
                    vb["tap_mask"],
                )
                vloss = float(
                    F.cross_entropy(
                        vlogits.reshape(-1, vlogits.shape[-1]).float(),
                        vb["targets"].reshape(-1),
                        ignore_index=-100,
                    ).item()
                )
            tr_l = running_loss / max(running_n, 1)
            running_loss = 0.0
            running_n = 0
            s2_history.append(
                {
                    "step": step,
                    "train_loss": round(tr_l, 4),
                    "val_loss": round(vloss, 4),
                    "lr": round(sched_s2.get_last_lr()[0], 6),
                }
            )
            print(
                f"[Stage 2] step {step}/{total_steps_s2} "
                f"train_loss={tr_l:.4f} val_loss={vloss:.4f}",
                flush=True,
            )
            if vloss < best_s2_val:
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

    s2_elapsed = time.time() - s2_t0
    best_s2 = torch.load(s2_best_path, map_location=device, weights_only=True)
    bert_model.load_state_dict(best_s2["state_dict"])
    bert_model.eval()

    # ------------------------------------------------------------------
    # Full Evaluation on val and locked blind test
    # ------------------------------------------------------------------
    val_eval = evaluate_split(data_dir, "val", motion_model, bert_model, tokenizer, device=device)
    test_eval = evaluate_split(data_dir, "test", motion_model, bert_model, tokenizer, device=device)

    total_elapsed = time.time() - t_start
    # L40S on Modal ~= $1.95/hr (~$0.00054/s)
    est_gpu_cost = round(total_elapsed * (1.95 / 3600.0), 4)

    result = {
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": {
            "causal_motion_conformer": n_params_s1,
            "motion_bert_for_typing": n_params_s2,
        },
        "stage1": {
            "epochs": s1_epochs,
            "steps": step_s1,
            "best_val_loss": round(best_s1_val, 4),
            "elapsed_s": round(s1_elapsed, 2),
            "history": s1_history,
        },
        "stage2": {
            "lm_stats": lm_stats,
            "steps": total_steps_s2,
            "best_val_loss": round(best_s2_val, 4),
            "elapsed_s": round(s2_elapsed, 2),
            "history": s2_history,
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
                "seed": seed,
                "stage1_config": motion_model.config,
                "bert_name": DEFAULT_BERT_NAME,
                "params": result["params"],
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
