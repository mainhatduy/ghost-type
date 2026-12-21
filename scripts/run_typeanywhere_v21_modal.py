"""Modal L40S evaluation & val-only hyperparameter tuning for GhostType v2.1.

Reuses existing Modal Volume `/vol/data_v2/full`, `/vol/runs_v2/full/motion_conformer.pt`,
and `/vol/runs_v2/full/motion_t5.pt` (never regenerates data or retrains Stage 1).

Usage:
    MODAL_PROFILE=redboyvn1789 uvx modal run scripts/run_typeanywhere_v21_modal.py --mode smoke
    MODAL_PROFILE=redboyvn1789 uvx modal run scripts/run_typeanywhere_v21_modal.py --mode full
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ghosttype-typeanywhere-v21"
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
    cpu=8,
    memory=32768,
    timeout=1800,
    volumes={VOL_PATH: vol},
)
def run_v21_pipeline(
    mode: str = "smoke",
    data_dir: str = "/vol/data_v2/full",
    run_dir: str = "/vol/runs_v2/full",
) -> dict[str, Any]:
    """Tune `WordLatticeLMDecoder` ONLY on `val`, then benchmark locked `val`/`test`/`real_hwt`."""
    import sys
    from collections import defaultdict

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import T5Config

    sys.path.insert(0, "/app")
    from research.typeanywhere_v1.evaluate import (
        _record_metric,
        compute_cer,
        compute_wer,
        evaluate_real_hwt_phrases,
        extract_soft_events_from_outputs,
        greedy_ctc_decode,
        heuristic_baseline_decode,
        match_peaks_and_score,
    )
    from research.typeanywhere_v1.features import extract_motion_features
    from research.typeanywhere_v1.motion_model import (
        CausalMotionConformer,
        detect_per_finger_taps,
    )
    from research.typeanywhere_v1.pipeline import key_logits_to_printable_probs
    from research.typeanywhere_v1.word_lattice_decoder import (
        LatticeConfig,
        WordLatticeLMDecoder,
    )
    from research.typeanywhere_v1.word_lm_decoder import (
        DEFAULT_T5_NAME,
        MotionWordT5,
        load_t5_tokenizer,
    )

    t_start = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_smoke = mode == "smoke"
    max_ep = 10 if is_smoke else None
    max_real = 5 if is_smoke else 25
    tune_n = 10 if is_smoke else 80

    # Load frozen Stage 1 v2 CausalMotionConformer
    rdir = Path(run_dir)
    s1_ckpt = torch.load(rdir / "motion_conformer.pt", map_location=dev, weights_only=True)
    motion_model = CausalMotionConformer(**s1_ckpt["config"]).to(dev)
    motion_model.load_state_dict(s1_ckpt["state_dict"], strict=False)
    motion_model.eval()
    print(f"[v2.1] Loaded Stage 1 v2 on {dev} (mode={mode})", flush=True)

    # Load frozen Stage 2 v2.0 MotionWordT5 for side-by-side Model D comparison
    t5_path = rdir / "motion_t5.pt"
    word_lm = None
    tokenizer = None
    if t5_path.exists():
        s2_ckpt = torch.load(t5_path, map_location=dev, weights_only=True)
        t5_cfg_dict = s2_ckpt.get("t5_config")
        if t5_cfg_dict is not None:
            word_lm = MotionWordT5(t5_config=T5Config.from_dict(t5_cfg_dict)).to(dev)
        else:
            word_lm = MotionWordT5(
                pretrained_name=s2_ckpt.get("pretrained_name", DEFAULT_T5_NAME)
            ).to(dev)
        word_lm.load_state_dict(s2_ckpt["state_dict"])
        word_lm.eval()
        tok_dir = rdir / "tokenizer"
        tokenizer = load_t5_tokenizer(str(tok_dir) if tok_dir.exists() else DEFAULT_T5_NAME)
        print("[v2.1] Loaded frozen MotionWordT5 for Model D comparison", flush=True)

    # Build shared lexicon + DistilGPT2 WordLatticeLMDecoder
    t_lex = time.perf_counter()
    lat = WordLatticeLMDecoder(cfg=LatticeConfig(), device=dev)
    print(
        f"[v2.1] Loaded WordLatticeLMDecoder (lexicon={len(lat.lexicon)}, lm=distilgpt2) "
        f"in {time.perf_counter() - t_lex:.1f}s",
        flush=True,
    )

    ddir = Path(data_dir)
    manifest = json.loads((ddir / "manifest.json").read_text(encoding="utf-8"))

    def cache_split_outputs(split: str) -> list[dict[str, Any]]:
        recs = manifest["splits"][split]
        if max_ep is not None:
            recs = recs[:max_ep]
        cached: list[dict[str, Any]] = []
        with torch.no_grad():
            for rec in recs:
                with np.load(ddir / rec["path"], allow_pickle=False) as d:
                    landmarks = d["landmarks"]
                    hand_present = d["hand_present"]
                    gt_peaks = d["frame_peak"]
                    gt_fingers = d["finger_id"]
                feats = extract_motion_features(landmarks, hand_present)
                x = torch.from_numpy(feats).unsqueeze(0).to(dev)
                out = motion_model(x)
                ctc_logits = out["ctc_logits"][0].float()
                cached.append(
                    {
                        "ref": rec["text"].lower(),
                        "style": rec["style_bucket"],
                        "elev": rec["elevation_bucket"],
                        "gt_peaks": gt_peaks,
                        "gt_fingers": gt_fingers,
                        "feats": feats,
                        "ctc_lp": F.log_softmax(ctc_logits, dim=-1).cpu(),
                        "ctc_np": ctc_logits.cpu().numpy(),
                        "ftap_p": torch.sigmoid(out["finger_tap_logits"][0]).float().cpu().numpy(),
                        "fcls_p": F.softmax(out["finger_logits"][0].float(), dim=-1).cpu().numpy(),
                        "key_l": out["key_logits"][0].float().cpu().numpy(),
                    }
                )
        return cached

    def prep_taps(item: dict[str, Any], event_thr: float) -> tuple[Any, Any, Any, Any, list[dict]]:
        evs = detect_per_finger_taps(
            item["ftap_p"],
            item["fcls_p"],
            item["key_l"],
            threshold=event_thr,
            same_finger_min_gap=4,
        )
        if not evs:
            return None, None, None, None, evs
        kp33 = np.stack([key_logits_to_printable_probs(e["key_logits"]) for e in evs], axis=0)
        efp = np.stack([e["event_finger_probs"] for e in evs], axis=0)
        tp = np.array([float(e["tap_prob"]) for e in evs], dtype=np.float32)
        t_sub = np.array([float(e["t_sub"]) for e in evs], dtype=np.float32)
        dt = np.empty_like(t_sub)
        dt[0] = 12.0
        if len(t_sub) > 1:
            dt[1:] = np.maximum(t_sub[1:] - t_sub[:-1], 0.5)
        return kp33, efp, tp, dt, evs

    print("[v2.1] Caching Stage 1 v2 outputs for val...", flush=True)
    val_cache = cache_split_outputs("val")
    print(f"[v2.1] val cached: {len(val_cache)} episodes", flush=True)

    # STRICT val-ONLY hyperparameter tuning (never touches test or real_hwt_test!)
    sweep_log: list[dict[str, Any]] = []
    tune_subset = val_cache[:tune_n]

    def eval_cfg_on_subset(cfg: LatticeConfig, event_thr: float) -> tuple[float, float]:
        lat.cfg = cfg
        cer_s = wer_s = 0.0
        for item in tune_subset:
            kp33, efp, tp, dt, _ = prep_taps(item, event_thr)
            if kp33 is None:
                pred = ""
            else:
                res = lat.decode(
                    kp33,
                    efp,
                    tp,
                    dt,
                    ctc_log_probs=item["ctc_lp"],
                    enable_drift=True,
                    top_k=1,
                )
                pred = res["text"]
            cer_s += compute_cer(pred, item["ref"])
            wer_s += compute_wer(pred, item["ref"])
        n = max(len(tune_subset), 1)
        return cer_s / n, wer_s / n

    if is_smoke:
        best_thr = 0.28
        best_cfg = LatticeConfig()
        c0, w0 = eval_cfg_on_subset(best_cfg, best_thr)
        sweep_log.append(
            {"stage": "smoke", "thr": best_thr, "cer": round(c0, 4), "wer": round(w0, 4)}
        )
    else:
        # Coordinate search strictly on val subset (donor 106194)
        best_cfg = LatticeConfig()
        best_thr = 0.28
        best_score = 1e9

        print("[Tune/val] Stage 1: event_threshold", flush=True)
        for thr in (0.28, 0.32, 0.35, 0.40):
            cer, wer = eval_cfg_on_subset(best_cfg, thr)
            sc = 0.50 * cer + 0.50 * wer
            sweep_log.append(
                {"stage": "event_thr", "val": thr, "cer": round(cer, 4), "wer": round(wer, 4)}
            )
            print(f"  thr={thr:.2f} -> cer={cer:.4f} wer={wer:.4f}", flush=True)
            if sc < best_score:
                best_score, best_thr = sc, thr

        print(
            "[Tune/val] Stage 2: (word_break_penalty, word_count_penalty, missed_space_cost)",
            flush=True,
        )
        for wbp, wcp, msc in (
            (0.40, 0.20, 4.0),
            (0.80, 0.50, 4.5),
            (1.20, 0.80, 5.5),
            (1.60, 1.00, 6.5),
            (0.80, 0.00, 4.5),
        ):
            cand = LatticeConfig(
                **{
                    **best_cfg.__dict__,
                    "word_break_penalty": wbp,
                    "word_count_penalty": wcp,
                    "missed_space_cost": msc,
                }
            )
            cer, wer = eval_cfg_on_subset(cand, best_thr)
            sc = 0.50 * cer + 0.50 * wer
            sweep_log.append(
                {
                    "stage": "breaks",
                    "word_break_penalty": wbp,
                    "word_count_penalty": wcp,
                    "missed_space_cost": msc,
                    "cer": round(cer, 4),
                    "wer": round(wer, 4),
                }
            )
            print(f"  wbp={wbp} wcp={wcp} msc={msc} -> cer={cer:.4f} wer={wer:.4f}", flush=True)
            if sc < best_score:
                best_score, best_cfg = sc, cand

        print("[Tune/val] Stage 3: (sigma_key, alpha_f, beta_drift)", flush=True)
        for sig, af, bd in (
            (0.50, 0.35, 1.2),
            (0.60, 0.35, 1.2),
            (0.70, 0.35, 1.2),
            (0.60, 0.20, 1.2),
            (0.60, 0.55, 1.2),
            (0.60, 0.35, 0.6),
            (0.60, 0.35, 2.0),
        ):
            cand = LatticeConfig(
                **{**best_cfg.__dict__, "sigma_key": sig, "alpha_f": af, "beta_drift": bd}
            )
            cer, wer = eval_cfg_on_subset(cand, best_thr)
            sc = 0.50 * cer + 0.50 * wer
            sweep_log.append(
                {
                    "stage": "spatial",
                    "sigma_key": sig,
                    "alpha_f": af,
                    "beta_drift": bd,
                    "cer": round(cer, 4),
                    "wer": round(wer, 4),
                }
            )
            print(f"  sig={sig} af={af} bd={bd} -> cer={cer:.4f} wer={wer:.4f}", flush=True)
            if sc < best_score:
                best_score, best_cfg = sc, cand

        print("[Tune/val] Stage 4: (lambda_lm, lambda_ctc, unigram_weight)", flush=True)
        for llm, lctc, uw in (
            (0.25, 0.25, 0.30),
            (0.45, 0.25, 0.30),
            (0.70, 0.25, 0.30),
            (0.95, 0.25, 0.30),
            (0.45, 0.50, 0.30),
            (0.45, 0.00, 0.30),
            (0.45, 0.25, 0.15),
            (0.45, 0.25, 0.50),
        ):
            cand = LatticeConfig(
                **{
                    **best_cfg.__dict__,
                    "lambda_lm": llm,
                    "lambda_ctc": lctc,
                    "unigram_weight": uw,
                }
            )
            cer, wer = eval_cfg_on_subset(cand, best_thr)
            sc = 0.50 * cer + 0.50 * wer
            sweep_log.append(
                {
                    "stage": "lm",
                    "lambda_lm": llm,
                    "lambda_ctc": lctc,
                    "unigram_weight": uw,
                    "cer": round(cer, 4),
                    "wer": round(wer, 4),
                }
            )
            print(f"  llm={llm} lctc={lctc} uw={uw} -> cer={cer:.4f} wer={wer:.4f}", flush=True)
            if sc < best_score:
                best_score, best_cfg = sc, cand

    lat.cfg = best_cfg
    print(f"[Tune/val] Selected event_threshold={best_thr} cfg={best_cfg.__dict__}", flush=True)

    def eval_full_split(cached: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
        model_names = (
            "baseline_0",
            "model_a_ctc_v2",
            "model_d_ghosttype_v2",
            "model_e_lattice_no_drift",
            "model_f_lattice_drift",
        )
        agg: dict[str, dict[str, Any]] = {
            m: {
                "cer_sum": 0.0,
                "wer_sum": 0.0,
                "n": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "f_ok": 0,
                "f_tot": 0,
                "by_style": defaultdict(lambda: {"cer_sum": 0.0, "wer_sum": 0.0, "n": 0}),
                "by_elev": defaultdict(lambda: {"cer_sum": 0.0, "wer_sum": 0.0, "n": 0}),
            }
            for m in model_names
        }

        for item in cached:
            ref = item["ref"]
            style = item["style"]
            elev = item["elev"]
            gt_peaks = item["gt_peaks"]
            gt_fingers = item["gt_fingers"]

            # Baseline 0
            b_peaks, b_fingers, b_text = heuristic_baseline_decode(item["feats"])
            tp0, fp0, fn0, fok0, ftot0 = match_peaks_and_score(
                b_peaks, gt_peaks, b_fingers, gt_fingers
            )
            _record_metric(agg["baseline_0"], b_text, ref, style, elev, tp0, fp0, fn0, fok0, ftot0)

            # Tap eval metrics (locked threshold 0.35 for exact v1.1/v2.0 parity)
            tap_evs = detect_per_finger_taps(
                item["ftap_p"], item["fcls_p"], item["key_l"], threshold=0.35, same_finger_min_gap=4
            )
            tp, fp, fn, fok, ftot = match_peaks_and_score(
                [int(e["frame"]) for e in tap_evs],
                gt_peaks,
                [int(e["finger_id"]) for e in tap_evs],
                gt_fingers,
            )

            # Model A (v2): greedy CTC
            pred_a = greedy_ctc_decode(item["ctc_np"])
            _record_metric(agg["model_a_ctc_v2"], pred_a, ref, style, elev, tp, fp, fn, fok, ftot)

            # Model D (v2.0): MotionWordT5 + CTC rescore
            pred_d = ""
            if word_lm is not None and tokenizer is not None:
                _, descs = extract_soft_events_from_outputs(
                    item["feats"],
                    item["ftap_p"],
                    item["fcls_p"],
                    item["key_l"],
                    event_threshold=0.18,
                    same_finger_min_gap=4,
                    key_gate=1.0,
                    key_temp=1.0,
                )
                if descs.shape[0] > 0:
                    cands_d = word_lm.decode_word_candidates(
                        tokenizer,
                        "",
                        descs,
                        ctc_log_probs=item["ctc_lp"].to(dev),
                        num_beams=4,
                        top_k=1,
                        lambda_ctc=0.30,
                        device=dev,
                    )
                    pred_d = cands_d[0] if cands_d else ""
            _record_metric(
                agg["model_d_ghosttype_v2"], pred_d, ref, style, elev, tp, fp, fn, fok, ftot
            )

            # Model E (v2.1 no drift) & Model F (v2.1 + auto 2D drift)
            kp33, efp, tp_arr, dt_arr, _ = prep_taps(item, best_thr)
            if kp33 is not None:
                pred_e = lat.decode(
                    kp33,
                    efp,
                    tp_arr,
                    dt_arr,
                    ctc_log_probs=item["ctc_lp"],
                    enable_drift=False,
                    top_k=1,
                )["text"]
                pred_f = lat.decode(
                    kp33,
                    efp,
                    tp_arr,
                    dt_arr,
                    ctc_log_probs=item["ctc_lp"],
                    enable_drift=True,
                    top_k=1,
                )["text"]
            else:
                pred_e = pred_f = ""

            _record_metric(
                agg["model_e_lattice_no_drift"], pred_e, ref, style, elev, tp, fp, fn, fok, ftot
            )
            _record_metric(
                agg["model_f_lattice_drift"], pred_f, ref, style, elev, tp, fp, fn, fok, ftot
            )

        summary: dict[str, Any] = {"split": split_name, "num_episodes": len(cached), "models": {}}
        for m in model_names:
            a = agg[m]
            n = max(a["n"], 1)
            prec = a["tp"] / max(a["tp"] + a["fp"], 1)
            rec_s = a["tp"] / max(a["tp"] + a["fn"], 1)
            f1 = 2.0 * prec * rec_s / max(prec + rec_s, 1e-8)
            summary["models"][m] = {
                "cer": round(a["cer_sum"] / n, 4),
                "wer": round(a["wer_sum"] / n, 4),
                "tap_precision": round(prec, 4),
                "tap_recall": round(rec_s, 4),
                "tap_f1": round(f1, 4),
                "finger_acc": round(a["f_ok"] / max(a["f_tot"], 1), 4),
                "by_style": {
                    k: {
                        "cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                        "wer": round(v["wer_sum"] / max(v["n"], 1), 4),
                        "n": v["n"],
                    }
                    for k, v in sorted(a["by_style"].items())
                },
                "by_elevation": {
                    k: {
                        "cer": round(v["cer_sum"] / max(v["n"], 1), 4),
                        "wer": round(v["wer_sum"] / max(v["n"], 1), 4),
                        "n": v["n"],
                    }
                    for k, v in sorted(a["by_elev"].items())
                },
            }
        return summary

    print("[v2.1] Evaluating locked val split...", flush=True)
    val_summary = eval_full_split(val_cache, "val")
    print("[v2.1] Caching & evaluating locked blind test split...", flush=True)
    test_cache = cache_split_outputs("test")
    test_summary = eval_full_split(test_cache, "test")

    print("[v2.1] Evaluating fixed 60 Hz real HWT phrases (106194 val, 173269 test)...", flush=True)
    real_val = evaluate_real_hwt_phrases(
        "106194",
        motion_model,
        word_lm,
        tokenizer,
        lattice_decoder=lat,
        device=dev,
        max_phrases=max_real,
        lattice_event_threshold=best_thr,
        tap_eval_threshold=0.35,
        lambda_ctc=0.30,
        max_examples=10,
    )
    real_test = evaluate_real_hwt_phrases(
        "173269",
        motion_model,
        word_lm,
        tokenizer,
        lattice_decoder=lat,
        device=dev,
        max_phrases=max_real,
        lattice_event_threshold=best_thr,
        tap_eval_threshold=0.35,
        lambda_ctc=0.30,
        max_examples=10,
    )

    elapsed = round(time.perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "version": "v2.2",
        "mode": mode,
        "elapsed_s": elapsed,
        "optimal_event_threshold": best_thr,
        "optimal_lattice_config": best_cfg.__dict__,
        "val_tune_sweep": sweep_log,
        "val": val_summary,
        "test": test_summary,
        "real_hwt_val_60hz": real_val,
        "real_hwt_test_60hz": real_test,
    }

    if not is_smoke:
        out_path = rdir / "metrics_v22.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        vol.commit()
    print(f"[v2.1] Done in {elapsed}s", flush=True)
    return report


@app.local_entrypoint()
def main(mode: str = "smoke", out_file: str = "outputs/modal_v21_metrics.json") -> None:
    report = run_v21_pipeline.remote(mode=mode)
    out_p = Path(out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file} (elapsed={report['elapsed_s']}s)")
    for split_k in ("val", "test"):
        print(f"=== {split_k.upper()} ===")
        for m, v in report[split_k]["models"].items():
            print(
                f"  {m:26s} CER={v['cer']:.4f} WER={v['wer']:.4f} "
                f"F1={v['tap_f1']:.4f} R={v['tap_recall']:.4f} FAcc={v['finger_acc']:.4f}"
            )
    for rk in ("real_hwt_val_60hz", "real_hwt_test_60hz"):
        r = report[rk]
        print(
            f"=== {rk} (n={r['num_phrases']}) === "
            f"F1={r['tap_f1']:.4f} R={r['tap_recall']:.4f} FAcc={r['finger_acc']:.4f} | "
            f"A={r['model_a_cer']:.4f}/{r['model_a_wer']:.4f} "
            f"D={r['model_d_cer']:.4f}/{r['model_d_wer']:.4f} "
            f"E={r.get('model_e_cer', 0):.4f}/{r.get('model_e_wer', 0):.4f} "
            f"F={r.get('model_f_cer', 0):.4f}/{r.get('model_f_wer', 0):.4f}"
        )
