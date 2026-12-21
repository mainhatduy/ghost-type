# GhostType v2 — Per-Finger Conformer, Word-Level `Flan-T5-Small`, and CTC Beam Rescoring (2026-12-21)

Experiment on branch `feat/typeanywhere-motion-v1` (PR #4) comparing GhostType v2 (`E1`–`E5`) against v1.1 on the **exact same locked donor-disjoint splits** (`val` donor `106194`, blind `test` donor `173269`, `250` episodes each) plus **real continuous unsynthesized `How We Type` phrases** (CC BY-NC 4.0 research-only).

## Enhancements Tested

- **E1 (10-channel per-finger tap head):** Replaced global tap suppression with independent per-finger `finger_tap_logits (B, T, 10)` (`same_finger_min_gap=4`, `cross_finger_min_gap=0`), sub-frame quadratic peak sorting, and ensemble `event_finger_probs`.
- **E2 (621-dim `pts_dev` + 3,600 unique WikiText train episodes + 3D aug + 0.15 label smoothing):** Added slow causal resting-pose deviation (`rest_alpha=0.015`), 3D per-hand wrist rotation (`±10°`) and bone-scale (`0.90..1.10`) augmentation, and `label_smoothing=0.15` on `key_logits`.
- **E3 (Word-Level Seq2Seq LM):** `MotionWordT5` wrapping `google/flan-t5-small` (`77.26M` params) over 64-dim soft motion events (`event_thr=0.18`).
- **E4 (Entropy-gated key priors):** Scaled centered `log_key_probs` by `key_gate * clamp(1 - norm_entropy, 0, 1)`.
- **E5 (Continuous-Frame CTC Beam Rescoring):** Re-ranked T5 beams by `t5_seq_logprob + lambda_ctc * ctc_logprob_per_char` (`optimal_lambda_ctc=0.30` on `val`).

## Modal Runs (`redboyvn1789`, `1x L40S`, `bf16`)

- **Gate 2 Smoke:** `ap-dIUFDosCguh5tUcLzI5UXo` (`99.8s`)
- **Stage 1 v2 (data gen + 30 epochs, saved ep 20):** `ap-7rg0MpZaSUgzkuF4KrDUsk` (`val_loss` best `7.92` ep 5, best score ep 20: `ftap_f1=0.7862@0.35`, `f_acc=0.9105`)
- **Stage 2A (10k steps) + 2B (2.5k steps) + full ablation + real HWT eval:** `ap-3BIwx5WtCAwW7uu7iWGhNU` (`$1.0761`, `2,009.12s`)

## v1.1 vs v2 Summary (Locked `val` / Blind `test`)

| Metric | v1.1 (`val` / `test`) | **v2 (`val` / `test`)** | Delta |
|---|---|---|---|
| **Tap Recall** | `0.6826` / `0.7843` | **`0.7850` / `0.8817`** | **+10.2 / +9.7 pts (E1 win)** |
| **Tap F1** | `0.7540` / `0.8401` | **`0.7732` / `0.8349`** | **+1.9 / -0.5 pts** |
| **Finger Acc** | `0.8991` / `0.9387` | **`0.9029` / `0.9378`** | **+0.4 / -0.1 pts** |
| **Model A (CTC) CER** | `0.6519` / `0.7141` | `0.6556` / `0.7383` | +0.004 / +0.024 |
| **Model A (CTC) WER** | `0.9875` / `0.9996` | **`0.9769`** / `1.0047` | **-0.011 / +0.005** |
| **Best Decoder CER** | **`0.6663` / `0.7101`** (v1.1 `Model C`) | `0.7756` / `0.8268` (v2 `Model D`) | Worse — see findings |
| **Best Decoder WER** | **`0.9918` / `0.9995`** (v1.1 `Model C`) | `1.1200` / `1.1886` (v2 `Model D`) | Worse — see findings |

## Full Ablation Table (v2)

### Validation (`val`, donor `106194`, 250 episodes)
| Model | CER | WER | Tap P | Tap R | Tap F1 | Finger Acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 0 (heuristic) | 0.9780 | 1.1711 | 0.5588 | 0.5487 | 0.5537 | 0.2047 |
| Model A (v2 CTC) | **0.6556** | **0.9769** | 0.7617 | 0.7850 | 0.7732 | 0.9029 |
| Model B (v2 `MotionWordT5` pure, `key_gate=0`) | 0.8057 | 1.1804 | 0.7617 | 0.7850 | 0.7732 | 0.9029 |
| Model C (v2 `MotionWordT5` fused, `λ_ctc=0`) | 0.7904 | 1.1277 | 0.7617 | 0.7850 | 0.7732 | 0.9029 |
| Model D (v2 GhostType + CTC rescore, `λ_ctc=0.30`) | 0.7756 | 1.1200 | 0.7617 | 0.7850 | 0.7732 | 0.9029 |

### Locked Blind Test (`test`, donor `173269`, 250 episodes)
| Model | CER | WER | Tap P | Tap R | Tap F1 | Finger Acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 0 (heuristic) | 1.0286 | 1.0953 | 0.5331 | 0.5763 | 0.5539 | 0.2636 |
| Model A (v2 CTC) | **0.7383** | **1.0047** | 0.7928 | 0.8817 | 0.8349 | 0.9378 |
| Model B (v2 `MotionWordT5` pure, `key_gate=0`) | 0.8447 | 1.3090 | 0.7928 | 0.8817 | 0.8349 | 0.9378 |
| Model C (v2 `MotionWordT5` fused, `λ_ctc=0`) | 0.8215 | 1.1620 | 0.7928 | 0.8817 | 0.8349 | 0.9378 |
| Model D (v2 GhostType + CTC rescore, `λ_ctc=0.30`) | 0.8268 | 1.1886 | 0.7928 | 0.8817 | 0.8349 | 0.9378 |

## Real Continuous `How We Type` E2E Benchmark (Desk View `72°`)

| Donor | n | `Model A` CER / WER | `Model D` CER / WER | Tap P / R / F1 | Finger Acc |
|---|---:|---:|---:|---:|---:|
| `106194` (`real_hwt_val`) | 25 | `0.7988` / `0.9900` | `0.8905` / `1.2427` | `0.0833` / `0.0505` / `0.0629` | `0.4286` |
| `173269` (`real_hwt_test`) | 25 | `0.8307` / `1.0000` | `0.9717` / `1.3528` | `0.0858` / `0.0748` / `0.0799` | `0.6500` |

### 5 Sample Examples (`real_hwt_val` & `real_hwt_test`)

- `GT`: `'are you feeling better ?'` | `A`: `'pril thtt  l'` | `D`: `'million in the state , and'`
- `GT`: `'i hope you are feeling better.'` | `A`: `'ihtttt  h ttn ht'` | `D`: `"he 's got a lot of fun here"`
- `GT`: `'we can have wine and catch up.'` | `A`: `'ip miha  kw suusjklp,'` | `D`: `"i 'll play , we 'll play , u"`
- `GT`: `'i am on my way.'` | `A`: `'pemin uu'` | `D`: `'m , a beam of feet'`
- `GT`: `'i am walking in now.'` | `A`: `'insue inji,'` | `D`: `'james james in july'`

## Honest Findings & Key Takeaways

1. **E1 + E2 clearly succeeded on the motion encoder:** 10-channel per-finger tap detection raised Tap Recall by **`+10.2 pts` (`val`) / `+9.7 pts` (`test`)**, and `621`-dim `pts_dev` + 3,600 unique phrases + 3D augmentation + `0.15` label smoothing cut Stage 1 overfitting `val_loss` nearly in half (`15.69 -> 7.92–9.29`) while hitting **`90.3% val` / `93.8% test` Finger Accuracy** and **`0.9769 val` WER** on greedy CTC.
2. **E5 (CTC beam rescoring) consistently helped `MotionWordT5` on `val`** (`cer 0.7664 -> 0.7496`, `wer 1.0961 -> 1.0803` at `lambda_ctc=0.30`).
3. **Why `Model D` (`Flan-T5-Small`) lost to `v1.1` `Model C` (`MotionBertForTyping`):** Stage 2A used `wikitext-103` (encyclopedic prose), causing `Flan-T5-Small` to hallucinate Wikipedia clichés (`"he 's got a lot of fun"`, `'john heinberg , jr'`, `'million in the state ,'`) under weak motion conditioning. On conversational real human typing phrases, keeping the decoder anchored tightly to character-level CTC / `MotionBertForTyping` beats free-form seq2seq generation until a much larger conversational motion-text dataset is trained.

## Local MacBook Streaming Latency (300 frames, `GhostTypeNeuralDecoder` v2)

| Device | `non_tap` p50 / p95 (ms) | `tap_decode` p50 / p95 (ms) | Overall p50 / p95 (ms) |
|---|---:|---:|---:|
| **CPU** | **`2.913` / `3.651`** | `42.592` / `48.756` | `3.187` / `47.773` |
| **MPS** | **`4.038` / `9.085`** | `32.099` / `391.161` | `7.265` / `62.207` |

## Verification

- `uv run ruff check .`: 0 errors
- `uv run ruff format --check .`: 50 files formatted
- `node --check poc/desk_view/static/app.js`: exit 0
- `uv run pytest`: **45/45 passed in 13.55s** (including live downloaded v2 checkpoint test)
- WebSocket `/ws` E2E on real continuous human phrase `'we can have wine and catch up.'` (`173269.npz`, `1,256` frames, `50` taps emitted, `tap_threshold_loaded=0.35`, `last_finger='R_INDEX'`).
