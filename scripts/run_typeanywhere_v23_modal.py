"""Modal L40S training & locked evaluation for GhostType v2.3 (Desk View Adaptation).

Reuses existing Modal Volume `/vol/data_v2/full` raw 3D episodes and compares the
frozen v2.2 Stage 1 checkpoint (`/vol/runs_v2/full/motion_conformer.pt`) against
v2.3 (`/vol/runs_v23/full/motion_conformer.pt`) on `angled_desk_view_stress`.

Usage:
    MODAL_PROFILE=redboyvn1789 uvx modal run scripts/run_typeanywhere_v23_modal.py --mode smoke
    MODAL_PROFILE=redboyvn1789 uvx modal run scripts/run_typeanywhere_v23_modal.py --mode full
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ghosttype-typeanywhere-v23"
VOL_NAME = "ghosttype-research-vol"
VOL_PATH = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=2.0.0",
        "scipy>=1.14.0",
        "torch>=2.4.0",
        "transformers>=4.46.0",
        "sentencepiece>=0.2.0",
        "accelerate>=1.0.0",
        "wordfreq>=3.1.1",
    )
    .add_local_dir("research", remote_path="/app/research")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


@app.function(
    gpu="L40S",
    cpu=16,
    memory=65536,
    timeout=3600,
    volumes={VOL_PATH: vol},
)
def run_v23_pipeline(
    mode: str = "smoke",
    data_dir: str = "/vol/data_v2/full",
    v22_run_dir: str = "/vol/runs_v2/full",
    out_run_dir: str = "/vol/runs_v23/full",
    views_per_episode: int = 2,
    epochs: int = 18,
    lr: float = 9e-4,
    batch_size: int = 48,
) -> dict[str, Any]:
    """Train Stage 1 v2.3 with Desk View + V-splay aug, tune on val, run stress bench."""
    import sys

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    sys.path.insert(0, "/app")
    from research.typeanywhere_v1.dataset import (
        PrecomputedMotionDataset,
        collate_motion_batch,
        precompute_projected_views,
    )
    from research.typeanywhere_v1.evaluate import (
        compute_cer,
        compute_wer,
        evaluate_angled_desk_view_stress,
        evaluate_real_hwt_phrases,
        greedy_ctc_decode,
        match_peaks_and_score,
    )
    from research.typeanywhere_v1.features import FEATURE_DIM, extract_motion_features
    from research.typeanywhere_v1.motion_model import (
        CausalMotionConformer,
        detect_per_finger_taps,
    )
    from research.typeanywhere_v1.pipeline import key_logits_to_printable_probs
    from research.typeanywhere_v1.word_lattice_decoder import (
        LatticeConfig,
        WordLatticeLMDecoder,
    )

    t_start = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_smoke = mode == "smoke"

    if is_smoke:
        views_per_episode = 1
        epochs = 2
        batch_size = 8
        max_train_ep = 24
        max_eval_ep = 10
        max_real = 5
        tune_n = 10
    else:
        max_train_ep = None
        max_eval_ep = None
        max_real = 25
        tune_n = 80

    out_dir = Path(out_run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ddir = Path(data_dir)
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))

    # 1. Precompute projected v2.3 feature views into RAM
    t_pre = time.perf_counter()
    train_views = precompute_projected_views(
        ddir,
        "train",
        views_per_episode=views_per_episode,
        workers=12 if not is_smoke else 4,
        seed=20261223,
        reproject=True,
        max_frames=960,
        max_episodes=max_train_ep,
    )
    val_views = precompute_projected_views(
        ddir,
        "val",
        views_per_episode=1,
        workers=8 if not is_smoke else 4,
        seed=20261224,
        reproject=False,
        max_frames=1200,
        max_episodes=max_eval_ep,
    )
    print(
        f"[v2.3] Precomputed {len(train_views)} train + {len(val_views)} val views "
        f"(dim={FEATURE_DIM}) in {time.perf_counter() - t_pre:.1f}s",
        flush=True,
    )

    train_ds = PrecomputedMotionDataset(train_views)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0 if is_smoke else 4,
        persistent_workers=not is_smoke,
        pin_memory=True,
        collate_fn=collate_motion_batch,
    )

    # 2. Train Stage 1 v2.3 CausalMotionConformer (665-dim)
    model_cfg = {
        "input_dim": FEATURE_DIM,
        "d_model": 280,
        "n_heads": 7,
        "n_layers": 6,
        "conv_kernel": 9,
        "attn_window": 96,
        "dropout": 0.18,
    }
    model = CausalMotionConformer(**model_cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = min(200, max(1, total_steps // 15))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    pos_weight = torch.tensor(12.0, device=dev)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    ce_finger = nn.CrossEntropyLoss(ignore_index=-100)
    ce_key = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.15)

    def _eval_val_stage1() -> dict[str, Any]:
        model.eval()
        cer_sum = 0.0
        n_ep = 0
        best_th = 0.35
        best_f1 = -1.0
        best_facc = 0.0
        th_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
        cached_val: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, Any]] = []
        with torch.no_grad():
            for item in val_views:
                x = torch.from_numpy(item["features"].astype(np.float32)).unsqueeze(0).to(dev)
                out = model(x)
                ctc_np = out["ctc_logits"][0].float().cpu().numpy()
                cer_sum += compute_cer(greedy_ctc_decode(ctc_np), item["text"].strip().lower())
                n_ep += 1
                ftap_p = torch.sigmoid(out["finger_tap_logits"][0]).float().cpu().numpy()
                fcls_p = F.softmax(out["finger_logits"][0].float(), dim=-1).cpu().numpy()
                key_l = out["key_logits"][0].float().cpu().numpy()
                cached_val.append((ftap_p, fcls_p, key_l, item["frame_peak"], item["finger_id"]))
        for th in th_grid:
            tp = fp = fn = fok = ftot = 0
            for ftap_p, fcls_p, key_l, gtp, gtf in cached_val:
                evs = detect_per_finger_taps(
                    ftap_p, fcls_p, key_l, threshold=th, same_finger_min_gap=4
                )
                t_i, fp_i, fn_i, ok_i, tot_i = match_peaks_and_score(
                    [e["frame"] for e in evs],
                    [int(p) for p in gtp],
                    [e["finger_id"] for e in evs],
                    [int(f) for f in gtf],
                )
                tp += t_i
                fp += fp_i
                fn += fn_i
                fok += ok_i
                ftot += tot_i
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
                best_facc = fok / max(ftot, 1)
        ctc_cer = cer_sum / max(n_ep, 1)
        score = ctc_cer - 0.35 * best_f1 - 0.15 * best_facc
        return {
            "ctc_cer": round(ctc_cer, 4),
            "tap_f1": round(best_f1, 4),
            "tap_threshold": best_th,
            "finger_acc": round(best_facc, 4),
            "score": round(score, 4),
        }

    best_score = float("inf")
    best_s1_metrics: dict[str, Any] = {}
    ckpt_path = out_dir / "motion_conformer.pt"
    step_idx = 0

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch["features"].to(dev, non_blocking=True)
            lengths = batch["lengths"].to(dev, non_blocking=True)
            ctc_t = batch["ctc_targets"].to(dev, non_blocking=True)
            ctc_l = batch["ctc_lengths"].to(dev, non_blocking=True)
            tap_t = batch["tap_targets"].to(dev, non_blocking=True)
            ftap_t = batch["per_finger_tap_targets"].to(dev, non_blocking=True)
            f_t = batch["finger_targets"].to(dev, non_blocking=True)
            k_t = batch["key_targets"].to(dev, non_blocking=True)

            b_sz, t_max, _ = x.shape
            mask = (torch.arange(t_max, device=dev).unsqueeze(0) < lengths.unsqueeze(1)).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                out = model(x)
                log_p = F.log_softmax(out["ctc_logits"].float(), dim=-1).transpose(0, 1)
                loss_ctc = ctc_loss_fn(log_p, ctc_t, lengths, ctc_l)
                raw_tap = bce_fn(out["tap_logits"].float(), tap_t)
                loss_tap = (raw_tap * mask).sum() / mask.sum().clamp_min(1.0)
                raw_ftap = bce_fn(out["finger_tap_logits"].float(), ftap_t)
                loss_ftap = (raw_ftap * mask.unsqueeze(-1)).sum() / (
                    mask.sum().clamp_min(1.0) * 10.0
                )
                loss_f = ce_finger(out["finger_logits"].float().reshape(-1, 10), f_t.reshape(-1))
                loss_k = ce_key(out["key_logits"].float().reshape(-1, 34), k_t.reshape(-1))
                loss = loss_ctc + 2.0 * loss_tap + 4.0 * loss_ftap + 1.0 * loss_f + 1.5 * loss_k

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step_idx += 1
            loss_sum += float(loss.item())
            n_batches += 1

        if ep == 1 or ep == epochs or (ep % 3 == 0):
            vm = _eval_val_stage1()
            tag = ""
            if vm["score"] < best_score:
                best_score = vm["score"]
                best_s1_metrics = {**vm, "epoch": ep}
                torch.save(
                    {"config": model_cfg, "state_dict": model.state_dict(), "val": best_s1_metrics},
                    ckpt_path,
                )
                vol.commit()
                tag = " [BEST]"
            print(
                f"[v2.3 Stage 1] ep {ep}/{epochs} loss={loss_sum / max(n_batches, 1):.4f} "
                f"ctc_cer={vm['ctc_cer']:.4f} ftap_f1={vm['tap_f1']:.4f}@{vm['tap_threshold']:.2f} "
                f"f_acc={vm['finger_acc']:.4f} score={vm['score']:.4f}{tag}",
                flush=True,
            )

    vol.commit()

    # Reload best Stage 1 v2.3 checkpoint
    s1_v23_ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model_v23 = CausalMotionConformer(**s1_v23_ckpt["config"]).to(dev)
    model_v23.load_state_dict(s1_v23_ckpt["state_dict"])
    model_v23.eval()

    # Load frozen v2.2 Stage 1 checkpoint for angled stress comparison
    v22_ckpt_path = Path(v22_run_dir) / "motion_conformer.pt"
    model_v22 = None
    if v22_ckpt_path.exists():
        s1_v22_ckpt = torch.load(v22_ckpt_path, map_location=dev, weights_only=True)
        model_v22 = CausalMotionConformer(**s1_v22_ckpt["config"]).to(dev)
        model_v22.load_state_dict(s1_v22_ckpt["state_dict"], strict=False)
        model_v22.eval()

    # 3. Load shared WordLatticeLMDecoder and tune ONLY on val
    lat = WordLatticeLMDecoder(cfg=LatticeConfig(), device=dev)

    def _cache_split(m: CausalMotionConformer, split: str) -> list[dict[str, Any]]:
        recs = manifest["splits"][split]
        if max_eval_ep is not None:
            recs = recs[:max_eval_ep]
        inc_desk = int(getattr(m, "input_dim", FEATURE_DIM)) >= 665
        cached: list[dict[str, Any]] = []
        with torch.no_grad():
            for rec in recs:
                with np.load(ddir / rec["path"], allow_pickle=False) as d:
                    feats = extract_motion_features(
                        d["landmarks"], d["hand_present"], include_desk_splay=inc_desk
                    )
                    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
                    out = m(x)
                    ctc_logits = out["ctc_logits"][0].float()
                    cached.append(
                        {
                            "text": rec["text"].strip().lower(),
                            "style_bucket": rec["style_bucket"],
                            "elevation_bucket": rec["elevation_bucket"],
                            "ctc_lp": F.log_softmax(ctc_logits, dim=-1).cpu(),
                            "pred_a": greedy_ctc_decode(ctc_logits.cpu().numpy()),
                            "ftap_p": torch.sigmoid(out["finger_tap_logits"][0])
                            .float()
                            .cpu()
                            .numpy(),
                            "fcls_p": F.softmax(out["finger_logits"][0].float(), dim=-1)
                            .cpu()
                            .numpy(),
                            "key_l": out["key_logits"][0].float().cpu().numpy(),
                            "gt_peaks": [int(p) for p in d["frame_peak"]],
                            "gt_fingers": [int(f) for f in d["finger_id"]],
                        }
                    )
        return cached

    val_cache = _cache_split(model_v23, "val")
    tune_cache = val_cache[:tune_n]

    best_cfg = LatticeConfig(enable_drift=True, enable_ctc_rescore=True)
    best_th = float(best_s1_metrics.get("tap_threshold", 0.35))
    best_obj = float("inf")
    for ev_th in [0.35, 0.45, 0.55, 0.65]:
        for wbp in [0.4, 0.8]:
            for lam_lm in [0.25, 0.45]:
                lat.cfg = LatticeConfig(
                    word_break_penalty=wbp,
                    lambda_lm=lam_lm,
                    lambda_ctc=0.25,
                    enable_drift=True,
                    enable_ctc_rescore=True,
                )
                cer_s = wer_s = 0.0
                for item in tune_cache:
                    evs = detect_per_finger_taps(
                        item["ftap_p"],
                        item["fcls_p"],
                        item["key_l"],
                        threshold=ev_th,
                        same_finger_min_gap=4,
                    )
                    if not evs:
                        pred = ""
                    else:
                        kp33 = np.stack(
                            [key_logits_to_printable_probs(e["key_logits"]) for e in evs], axis=0
                        )
                        efp = np.stack([e["event_finger_probs"] for e in evs], axis=0)
                        tp_a = np.array([e["tap_prob"] for e in evs], dtype=np.float32)
                        res = lat.decode(
                            kp33, efp, tp_a, ctc_log_probs=item["ctc_lp"].to(dev), top_k=1
                        )
                        pred = res["text"]
                    cer_s += compute_cer(pred, item["text"])
                    wer_s += compute_wer(pred, item["text"])
                n_t = max(len(tune_cache), 1)
                c_m, w_m = cer_s / n_t, wer_s / n_t
                obj = 0.5 * c_m + 0.5 * w_m
                if obj < best_obj:
                    best_obj = obj
                    best_th = ev_th
                    best_cfg = LatticeConfig(**lat.cfg.__dict__)

    lat.cfg = best_cfg
    print(
        f"[v2.3 Tune/val] ev_th={best_th} wbp={best_cfg.word_break_penalty} "
        f"lambda_lm={best_cfg.lambda_lm} obj={best_obj:.4f}",
        flush=True,
    )

    def _eval_cached(cache: list[dict[str, Any]]) -> dict[str, Any]:
        a_cer = a_wer = e_cer = e_wer = f_cer = f_wer = 0.0
        tp = fp = fn = fok = ftot = 0
        for item in cache:
            a_cer += compute_cer(item["pred_a"], item["text"])
            a_wer += compute_wer(item["pred_a"], item["text"])
            evs = detect_per_finger_taps(
                item["ftap_p"],
                item["fcls_p"],
                item["key_l"],
                threshold=best_th,
                same_finger_min_gap=4,
            )
            t_i, fp_i, fn_i, ok_i, tot_i = match_peaks_and_score(
                [e["frame"] for e in evs],
                item["gt_peaks"],
                [e["finger_id"] for e in evs],
                item["gt_fingers"],
            )
            tp += t_i
            fp += fp_i
            fn += fn_i
            fok += ok_i
            ftot += tot_i
            if not evs:
                pe = pf = ""
            else:
                kp33 = np.stack(
                    [key_logits_to_printable_probs(e["key_logits"]) for e in evs], axis=0
                )
                efp = np.stack([e["event_finger_probs"] for e in evs], axis=0)
                tp_a = np.array([e["tap_prob"] for e in evs], dtype=np.float32)
                ctc_d = item["ctc_lp"].to(dev)
                pe = lat.decode(kp33, efp, tp_a, ctc_log_probs=ctc_d, enable_drift=False, top_k=1)[
                    "text"
                ]
                pf = lat.decode(kp33, efp, tp_a, ctc_log_probs=ctc_d, enable_drift=True, top_k=1)[
                    "text"
                ]
            e_cer += compute_cer(pe, item["text"])
            e_wer += compute_wer(pe, item["text"])
            f_cer += compute_cer(pf, item["text"])
            f_wer += compute_wer(pf, item["text"])
        n = max(len(cache), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return {
            "num_episodes": len(cache),
            "tap_f1": round(2 * prec * rec / max(prec + rec, 1e-8), 4),
            "tap_precision": round(prec, 4),
            "tap_recall": round(rec, 4),
            "finger_acc": round(fok / max(ftot, 1), 4),
            "model_a_cer": round(a_cer / n, 4),
            "model_a_wer": round(a_wer / n, 4),
            "model_e_cer": round(e_cer / n, 4),
            "model_e_wer": round(e_wer / n, 4),
            "model_f_cer": round(f_cer / n, 4),
            "model_f_wer": round(f_wer / n, 4),
        }

    eval_val = _eval_cached(val_cache)
    test_cache = _cache_split(model_v23, "test")
    eval_test = _eval_cached(test_cache)

    real_val = evaluate_real_hwt_phrases(
        "106194",
        model_v23,
        None,
        None,
        lattice_decoder=lat,
        device=dev,
        max_phrases=max_real,
        lattice_event_threshold=best_th,
        tap_eval_threshold=best_th,
    )
    real_test = evaluate_real_hwt_phrases(
        "173269",
        model_v23,
        None,
        None,
        lattice_decoder=lat,
        device=dev,
        max_phrases=max_real,
        lattice_event_threshold=best_th,
        tap_eval_threshold=best_th,
    )

    stress_v23 = evaluate_angled_desk_view_stress(
        model_v23,
        lat,
        data_dir=ddir,
        donor="173269",
        device=dev,
        max_synth_episodes=10 if is_smoke else 80,
        max_real_phrases=max_real,
        event_threshold=best_th,
        use_resampler=True,
    )
    stress_v22 = None
    if model_v22 is not None:
        stress_v22 = evaluate_angled_desk_view_stress(
            model_v22,
            lat,
            data_dir=ddir,
            donor="173269",
            device=dev,
            max_synth_episodes=10 if is_smoke else 80,
            max_real_phrases=max_real,
            event_threshold=0.40,
            use_resampler=False,
        )

    metadata = {
        "version": "v2.3",
        "decoder_mode": "word_lattice",
        "input_dim": FEATURE_DIM,
        "include_desk_splay": True,
        "optimal_tap_threshold": best_th,
        "optimal_event_threshold": best_th,
        "event_threshold": best_th,
        "lattice_lm_name": "distilgpt2",
        "lattice_load_lm": True,
        "lattice_config": {
            k: v for k, v in best_cfg.__dict__.items() if isinstance(v, (bool, int, float, str))
        },
        "stage1_best": best_s1_metrics,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    results = {
        "mode": mode,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "stage1_best": best_s1_metrics,
        "metadata": metadata,
        "eval_val": eval_val,
        "eval_test": eval_test,
        "real_hwt_val_60hz": real_val,
        "real_hwt_test_60hz": real_test,
        "angled_desk_view_stress_v23": stress_v23,
        "angled_desk_view_stress_v22": stress_v22,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    vol.commit()
    return results


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=1200,
    volumes={VOL_PATH: vol},
)
def run_v231_tune_only(
    data_dir: str = "/vol/data_v2/full",
    out_run_dir: str = "/vol/runs_v23/full",
    v22_run_dir: str = "/vol/runs_v2/full",
) -> dict[str, Any]:
    """Fast val-only coordinate sweep over WordLatticeConfig on frozen Stage 1 v2.3."""
    import sys

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/app")
    from research.typeanywhere_v1.evaluate import (
        compute_cer,
        compute_wer,
        evaluate_angled_desk_view_stress,
        evaluate_real_hwt_phrases,
        greedy_ctc_decode,
        match_peaks_and_score,
    )
    from research.typeanywhere_v1.features import FEATURE_DIM, extract_motion_features
    from research.typeanywhere_v1.motion_model import (
        CausalMotionConformer,
        detect_per_finger_taps,
    )
    from research.typeanywhere_v1.pipeline import key_logits_to_printable_probs
    from research.typeanywhere_v1.word_lattice_decoder import (
        LatticeConfig,
        WordLatticeLMDecoder,
    )

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_run_dir)
    ckpt_path = out_dir / "motion_conformer.pt"
    s1_ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model_v23 = CausalMotionConformer(**s1_ckpt["config"]).to(dev)
    model_v23.load_state_dict(s1_ckpt["state_dict"])
    model_v23.eval()
    best_s1_metrics = s1_ckpt.get("val", {})
    print(f"[v2.3.1] Loaded frozen Stage 1 v2.3 (input_dim={model_v23.input_dim})", flush=True)

    lat = WordLatticeLMDecoder(cfg=LatticeConfig(), device=dev)
    ddir = Path(data_dir)
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))

    def _cache_split(m: CausalMotionConformer, split: str) -> list[dict[str, Any]]:
        recs = manifest["splits"][split]
        inc_desk = int(getattr(m, "input_dim", FEATURE_DIM)) >= 665
        cached: list[dict[str, Any]] = []
        with torch.no_grad():
            for rec in recs:
                with np.load(ddir / rec["path"], allow_pickle=False) as d:
                    feats = extract_motion_features(
                        d["landmarks"], d["hand_present"], include_desk_splay=inc_desk
                    )
                    x = torch.from_numpy(feats).unsqueeze(0).to(dev)
                    out = m(x)
                    ctc_logits = out["ctc_logits"][0].float()
                    cached.append(
                        {
                            "text": rec["text"].strip().lower(),
                            "ctc_lp": F.log_softmax(ctc_logits, dim=-1).cpu(),
                            "pred_a": greedy_ctc_decode(ctc_logits.cpu().numpy()),
                            "ftap_p": torch.sigmoid(out["finger_tap_logits"][0])
                            .float()
                            .cpu()
                            .numpy(),
                            "fcls_p": F.softmax(out["finger_logits"][0].float(), dim=-1)
                            .cpu()
                            .numpy(),
                            "key_l": out["key_logits"][0].float().cpu().numpy(),
                            "gt_peaks": [int(p) for p in d["frame_peak"]],
                            "gt_fingers": [int(f) for f in d["finger_id"]],
                        }
                    )
        return cached

    # Strictly cache ONLY val (donor 106194, n=250) during tuning
    val_cache = _cache_split(model_v23, "val")
    evs_by_th: dict[float, list[tuple[np.ndarray, np.ndarray, np.ndarray] | None]] = {}
    for th in [0.50, 0.55, 0.60, 0.65]:
        items_evs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
        for item in val_cache:
            evs = detect_per_finger_taps(
                item["ftap_p"],
                item["fcls_p"],
                item["key_l"],
                threshold=th,
                same_finger_min_gap=4,
            )
            if not evs:
                items_evs.append(None)
            else:
                kp33 = np.stack(
                    [key_logits_to_printable_probs(e["key_logits"]) for e in evs], axis=0
                )
                efp = np.stack([e["event_finger_probs"] for e in evs], axis=0)
                tp_a = np.array([e["tap_prob"] for e in evs], dtype=np.float32)
                items_evs.append((kp33, efp, tp_a))
        evs_by_th[th] = items_evs

    def _score_val(th: float, cfg_dict: dict[str, Any]) -> tuple[float, float, float]:
        lat.cfg = LatticeConfig(**cfg_dict)
        cer_s = wer_s = 0.0
        for item, ev_pack in zip(val_cache, evs_by_th[th], strict=True):
            if ev_pack is None:
                pred = ""
            else:
                kp33, efp, tp_a = ev_pack
                pred = lat.decode(
                    kp33,
                    efp,
                    tp_a,
                    ctc_log_probs=item["ctc_lp"].to(dev),
                    enable_drift=True,
                    top_k=1,
                )["text"]
            cer_s += compute_cer(pred, item["text"])
            wer_s += compute_wer(pred, item["text"])
        n_v = max(len(val_cache), 1)
        cer_m, wer_m = cer_s / n_v, wer_s / n_v
        return 0.45 * cer_m + 0.55 * wer_m, cer_m, wer_m

    cur_th = 0.65
    cur_cfg: dict[str, Any] = {
        "alpha_f": 0.50,
        "word_break_penalty": 1.10,
        "word_count_penalty": 0.90,
        "missed_space_cost": 5.50,
        "lambda_lm": 0.40,
        "unigram_weight": 0.35,
        "lambda_ctc": 0.25,
        "enable_drift": True,
        "enable_ctc_rescore": True,
    }
    best_obj, best_cer, best_wer = _score_val(cur_th, cur_cfg)
    sweep_log: list[dict[str, Any]] = [
        {
            "step": "init",
            "th": cur_th,
            "cfg": dict(cur_cfg),
            "obj": round(best_obj, 4),
            "cer": round(best_cer, 4),
            "wer": round(best_wer, 4),
        }
    ]
    print(
        f"[v2.3.1 Sweep] init th={cur_th} obj={best_obj:.4f} cer={best_cer:.4f} wer={best_wer:.4f}",
        flush=True,
    )

    axes: list[tuple[str, list[Any]]] = [
        ("event_threshold", [0.50, 0.55, 0.60, 0.65]),
        ("alpha_f", [0.35, 0.50, 0.65]),
        ("word_break_penalty", [0.80, 1.10, 1.40]),
        ("word_count_penalty", [0.60, 0.90, 1.25]),
        ("missed_space_cost", [4.50, 5.50, 6.50]),
        ("lambda_lm", [0.25, 0.40, 0.55]),
        ("unigram_weight", [0.25, 0.35, 0.45]),
    ]
    for param, vals in axes:
        for v in vals:
            if param == "event_threshold":
                if v == cur_th:
                    continue
                obj, cm, wm = _score_val(float(v), cur_cfg)
                if obj < best_obj:
                    best_obj, best_cer, best_wer = obj, cm, wm
                    cur_th = float(v)
                    print(
                        f"[v2.3.1 Sweep] NEW BEST {param}={v}: "
                        f"obj={obj:.4f} cer={cm:.4f} wer={wm:.4f}",
                        flush=True,
                    )
            else:
                if v == cur_cfg[param]:
                    continue
                trial = dict(cur_cfg)
                trial[param] = float(v)
                obj, cm, wm = _score_val(cur_th, trial)
                if obj < best_obj:
                    best_obj, best_cer, best_wer = obj, cm, wm
                    cur_cfg = trial
                    print(
                        f"[v2.3.1 Sweep] NEW BEST {param}={v}: "
                        f"obj={obj:.4f} cer={cm:.4f} wer={wm:.4f}",
                        flush=True,
                    )
            sweep_log.append(
                {
                    "param": param,
                    "val": v,
                    "obj": round(obj, 4),
                    "cer": round(cm, 4),
                    "wer": round(wm, 4),
                }
            )

    best_cfg = LatticeConfig(**cur_cfg)
    lat.cfg = best_cfg
    print(
        f"[v2.3.1 Selected] th={cur_th} cfg={cur_cfg} "
        f"val_obj={best_obj:.4f} val_cer={best_cer:.4f} val_wer={best_wer:.4f}",
        flush=True,
    )

    def _eval_cached(cache: list[dict[str, Any]]) -> dict[str, Any]:
        a_cer = a_wer = e_cer = e_wer = f_cer = f_wer = 0.0
        tp = fp = fn = fok = ftot = 0
        for item in cache:
            a_cer += compute_cer(item["pred_a"], item["text"])
            a_wer += compute_wer(item["pred_a"], item["text"])
            evs = detect_per_finger_taps(
                item["ftap_p"],
                item["fcls_p"],
                item["key_l"],
                threshold=cur_th,
                same_finger_min_gap=4,
            )
            t_i, fp_i, fn_i, ok_i, tot_i = match_peaks_and_score(
                [e["frame"] for e in evs],
                item["gt_peaks"],
                [e["finger_id"] for e in evs],
                item["gt_fingers"],
            )
            tp += t_i
            fp += fp_i
            fn += fn_i
            fok += ok_i
            ftot += tot_i
            if not evs:
                pe = pf = ""
            else:
                kp33 = np.stack(
                    [key_logits_to_printable_probs(e["key_logits"]) for e in evs], axis=0
                )
                efp = np.stack([e["event_finger_probs"] for e in evs], axis=0)
                tp_a = np.array([e["tap_prob"] for e in evs], dtype=np.float32)
                ctc_d = item["ctc_lp"].to(dev)
                pe = lat.decode(kp33, efp, tp_a, ctc_log_probs=ctc_d, enable_drift=False, top_k=1)[
                    "text"
                ]
                pf = lat.decode(kp33, efp, tp_a, ctc_log_probs=ctc_d, enable_drift=True, top_k=1)[
                    "text"
                ]
            e_cer += compute_cer(pe, item["text"])
            e_wer += compute_wer(pe, item["text"])
            f_cer += compute_cer(pf, item["text"])
            f_wer += compute_wer(pf, item["text"])
        n = max(len(cache), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return {
            "num_episodes": len(cache),
            "tap_f1": round(2 * prec * rec / max(prec + rec, 1e-8), 4),
            "tap_precision": round(prec, 4),
            "tap_recall": round(rec, 4),
            "finger_acc": round(fok / max(ftot, 1), 4),
            "model_a_cer": round(a_cer / n, 4),
            "model_a_wer": round(a_wer / n, 4),
            "model_e_cer": round(e_cer / n, 4),
            "model_e_wer": round(e_wer / n, 4),
            "model_f_cer": round(f_cer / n, 4),
            "model_f_wer": round(f_wer / n, 4),
        }

    # Now evaluate locked splits ONCE with val-selected config
    eval_val = _eval_cached(val_cache)
    test_cache = _cache_split(model_v23, "test")
    eval_test = _eval_cached(test_cache)

    real_val = evaluate_real_hwt_phrases(
        "106194",
        model_v23,
        None,
        None,
        lattice_decoder=lat,
        device=dev,
        max_phrases=25,
        lattice_event_threshold=cur_th,
        tap_eval_threshold=cur_th,
    )
    real_test = evaluate_real_hwt_phrases(
        "173269",
        model_v23,
        None,
        None,
        lattice_decoder=lat,
        device=dev,
        max_phrases=25,
        lattice_event_threshold=cur_th,
        tap_eval_threshold=cur_th,
    )
    stress_v23 = evaluate_angled_desk_view_stress(
        model_v23,
        lat,
        data_dir=ddir,
        donor="173269",
        device=dev,
        max_synth_episodes=80,
        max_real_phrases=25,
        event_threshold=cur_th,
        use_resampler=True,
    )

    metadata = {
        "version": "v2.3.1",
        "decoder_mode": "word_lattice",
        "input_dim": FEATURE_DIM,
        "include_desk_splay": True,
        "optimal_tap_threshold": cur_th,
        "optimal_event_threshold": cur_th,
        "event_threshold": cur_th,
        "lattice_lm_name": "distilgpt2",
        "lattice_load_lm": True,
        "lattice_config": {
            k: v for k, v in best_cfg.__dict__.items() if isinstance(v, (bool, int, float, str))
        },
        "stage1_best": best_s1_metrics,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    results = {
        "version": "v2.3.1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "val_objective": round(best_obj, 4),
        "sweep_log": sweep_log,
        "metadata": metadata,
        "eval_val": eval_val,
        "eval_test": eval_test,
        "real_hwt_val_60hz": real_val,
        "real_hwt_test_60hz": real_test,
        "angled_desk_view_stress_v23": stress_v23,
    }
    (out_dir / "results_v231.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    vol.commit()
    return results


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    tune_only: bool = False,
    out: str = "outputs/typeanywhere_v23_results.json",
) -> None:
    res = run_v231_tune_only.remote() if tune_only else run_v23_pipeline.remote(mode=mode)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
