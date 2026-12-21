# TypeAnywhere Motion v1.1 Results (2026-12-21)

Keyboard-free hand-motion typing decoder (`CausalMotionConformer` + `MotionBertForTyping`) trained on donor-disjoint `How We Type` Motion-Matching trajectories (CC BY-NC 4.0 research-only; `.npz` / `.pt` kept out of Git).

## Root-Cause Fixes (v1 -> v1.1)

1. **Unit-scaled 495-dim causal features (`features.py`):** Replaced unscaled `±300` depth accelerations with depth-smoothed (`z_ema_alpha=0.45`) 1-step and 2-step causal velocities, calibration-free slow wrist excursion (`wrist_disp`, `home_alpha=0.012`), and bend velocity (`bend_vel`). Clamped all channels to `[-4.0, 4.0]`.
2. **Fixed Left-hand `e_y` palm basis & non-degenerate inter-hand basis (`features.py`):** `dot(e_y, MIDDLE_MCP - WRIST) > 0` now holds on both Left (`slot 0`) and Right (`slot 1`) hands; inter-hand wrist basis sums distal (`e_y`) and palmar (`e_z`) axes so opposite `e_x` vectors never cancel.
3. **Conformer input stem (`motion_model.py`):** Moved `LayerNorm` after `Linear(495, d_model)` (`Linear -> LayerNorm -> SiLU -> Dropout`) so no single noisy channel can rescale the remaining 494 channels. Scaled up to `d_model=224, n_layers=6, n_heads=7, conv_kernel=9` (`5,899,344` params).
4. **Episode & target alignment (`dataset.py`):** Disabled unmodeled typo insertions (`typo_prob=0.0`), tightened `tap_sigma=1.0`, reduced `tap_pos_weight` from `6.0` to `2.0`, added 50% `180°` image rotation and `z_scale in [0.35, 1.35]` augmentation, and precomputed `3x` train views (`9,000` sequences) into RAM.
5. **Gated Stage 2 + Stage-1-posterior adaptation (`contextual_decoder.py`):** Added explicit `key_gate` with centered/clamped `log_key_probs` (`[-6, 6]`), trained Phase 2A for `10,000` steps on `150,000` filtered `wikitext-103` pairs with non-thumb spacebar masks, adapted Phase 2B for `1,500` steps on frozen Stage 1 train posteriors (`8,550` sequences), and calibrated `optimal_tap_threshold=0.35` and `optimal_prior_alpha=0.45` strictly on `val`.

## Modal Runs (`redboyvn1789`, `1x L40S`, `bf16`)

- **Gate 2 Smoke:** `ap-0AGytT91X1d8wDEEYGHrMX` (`$0.0170`)
- **Gate 3 Full:** `ap-6M4kgHi3xI84zZraoRV2Y9` (`$1.7793`, `3,343.99s` wall including `29.25s` data gen and `137.2s` view precompute)
  - Stage 1 best `val` score: `0.8246` (ep 40, `ctc_cer=0.6514`, `tap_f1=0.7552@0.35`, `f_acc=0.8985`)
  - Stage 2A: `10,000` steps, `pure_acc=0.3874`, `fused_acc=1.0000`, `val_loss=0.0001`
  - Stage 2B: `1,500` steps, `val_model_c_cer=0.6684` (prior-alpha tuned `0.45 -> 0.6663`)

## v1 -> v1.1 Headline Delta

| Metric | v1 (`val` / `test`) | **v1.1 (`val` / `test`)** |
|---|---|---|
| **Model C CER** | `1.9142` / `1.9664` | **`0.6663` / `0.7101`** (-65% / -64%) |
| **Tap Precision** | `0.4596` / `0.4648` | **`0.8421` / `0.9045`** |
| **Tap F1** | `0.6290` / `0.6337` | **`0.7540` / `0.8401`** |
| **Finger Acc** | `0.3363` / `0.1817` | **`0.8991` / `0.9387`** |

## Full Model Comparison (`val` = donor `106194`, blind `test` = donor `173269`)

### Validation (`val`, 250 episodes)
| Model | CER | WER | Tap P | Tap R | Tap F1 | Finger Acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 0 (heuristic) | 1.0164 | 1.1916 | 0.5410 | 0.5557 | 0.5482 | 0.1951 |
| Model A (`CausalMotionConformer` CTC) | 0.6519 | 0.9875 | 0.8421 | 0.6826 | 0.7540 | 0.8991 |
| Model B (pure TypeAnywhere, `key_gate=0`) | 0.7054 | 1.0261 | 0.8421 | 0.6826 | 0.7540 | 0.8991 |
| **Model C (GhostType motion-fused)** | **0.6663** | **0.9918** | **0.8421** | **0.6826** | **0.7540** | **0.8991** |

### Locked Blind Test (`test`, 250 episodes)
| Model | CER | WER | Tap P | Tap R | Tap F1 | Finger Acc |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 0 (heuristic) | 1.0459 | 1.1143 | 0.5306 | 0.6034 | 0.5647 | 0.2526 |
| Model A (`CausalMotionConformer` CTC) | 0.7141 | 0.9996 | 0.9045 | 0.7843 | 0.8401 | 0.9387 |
| Model B (pure TypeAnywhere, `key_gate=0`) | 0.7295 | 1.1402 | 0.9045 | 0.7843 | 0.8401 | 0.9387 |
| **Model C (GhostType motion-fused)** | **0.7101** | **0.9995** | **0.9045** | **0.7843** | **0.8401** | **0.9387** |

## Model C Stratified CER (Style & Elevation)

| Slice | `val` CER (n) | `test` CER (n) |
|---|---:|---:|
| `10-finger` | 0.6428 (50) | 0.6981 (50) |
| `8-finger` | 0.6404 (50) | 0.7302 (50) |
| `6-finger` | 0.6883 (50) | 0.7069 (50) |
| `4-finger` | 0.7198 (50) | 0.7057 (50) |
| `2-finger` | 0.6403 (50) | 0.7095 (50) |
| `front` (35–55°) | 0.6603 (125) | 0.7164 (125) |
| `desk_view` (62–82°) | 0.6723 (125) | 0.7038 (125) |

## Local MacBook Streaming Latency (300 frames, `GhostTypeNeuralDecoder`)

| Device | `p50` (ms) | `p95` (ms) | `mean` (ms) | `max` (ms) |
|---|---:|---:|---:|---:|
| **CPU** | **1.561** | **13.466** | 2.944 | 16.469 |
| MPS | 2.038 | 50.696 | 13.700 | 380.191 |

## Verification

- `uv run ruff check .`: 0 errors
- `uv run ruff format --check .`: 48 files formatted
- `node --check poc/desk_view/static/app.js`: exit 0
- `uv run pytest`: 45/45 passed in 7.37s (including live downloaded v1.1 checkpoint test)
