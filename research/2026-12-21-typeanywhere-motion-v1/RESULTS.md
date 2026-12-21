# GhostType TypeAnywhere Motion v1 — Results

## Summary

End-to-end keyboard-free training and evaluation pipeline combining a causal palm-invariant `CausalMotionConformer` (`3,640,358` params) with a TypeAnywhere (`CHI 2022`) style `MotionBertForTyping` contextual decoder (`29,068,321` params, `google/bert_uncased_L-4_H-512_A-8`).

- **Zero leakage:** Strict donor-disjoint (`train`: `221357`, `915322`, `216367`; `val`: `106194`; `test`: `173269`) and phrase-disjoint (`190` train / `50` val / `50` test) splits, plus automated 5-gram filtering against `val` and `test` on `Salesforce/wikitext` (`wikitext-103-raw-v1`).
- **License:** `How We Type` derived episodes are CC BY-NC 4.0 research-only and excluded from Git.
- **Modal Runs (`redboyvn1789`, `L40S`, `bf16`):**
  - Gate 1 smoke: `ap-Fn15BAmpiAptqYZ4YnfJdf` (`$0.011`, passed)
  - Full data gen (3,500 episodes on `cpu=16`, `30.58s`) + Stage 1 (12 epochs, best `val_loss=9.1341`): `ap-krmelxhPVcqj97ItoPtsn3`
  - Stage 2 (120,000 filtered LM pairs, 1,875 steps, best `val_loss=0.0431`) + `val`/`test` eval: `ap-Niglvwc6hmxOyfEdBZwH15` (`$0.494`)
  - **Estimated total Modal cost:** `~$0.90` (under `$3.00` hard budget cap).

## Validation Results (`val`, unseen donor `106194`, 250 episodes)

| Model | CER | WER | Tap F1 | Tap P | Tap R | Finger Acc | Front CER | Desk View CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 0 (Heuristic) | 1.0181 | 1.2468 | 0.5885 | 0.5653 | 0.6136 | 0.1020 | 1.0040 | 1.0322 |
| Model A (`CausalMotionConformer` CTC) | **0.7288** | 1.1020 | 0.6132 | 0.4644 | 0.9025 | 0.3363 | 0.7251 | 0.7324 |
| Model B (Pure TypeAnywhere) | 1.8788 | 1.0000 | 0.6132 | 0.4644 | 0.9025 | 0.3363 | 1.9080 | 1.8497 |
| Model C (Full GhostType) | 1.9142 | 1.0000 | 0.6132 | 0.4644 | 0.9025 | 0.3363 | 1.9413 | 1.8870 |

## Blind Locked Test Results (`test`, unseen donor `173269`, 250 episodes)

| Model | CER | WER | Tap F1 | Tap P | Tap R | Finger Acc | Front CER | Desk View CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 0 (Heuristic) | 1.0374 | 1.1788 | 0.6037 | 0.5722 | 0.6389 | 0.0928 | 1.0171 | 1.0577 |
| Model A (`CausalMotionConformer` CTC) | **0.7251** | 1.0783 | 0.6110 | 0.4578 | 0.9184 | 0.1817 | 0.7228 | 0.7273 |
| Model B (Pure TypeAnywhere) | 1.9334 | 1.0000 | 0.6110 | 0.4578 | 0.9184 | 0.1817 | 1.9254 | 1.9413 |
| Model C (Full GhostType) | 1.9664 | 1.0000 | 0.6110 | 0.4578 | 0.9184 | 0.1817 | 1.9513 | 1.9815 |

### Stratified `Model C` CER by Style Bucket

| Style | `val` CER | `val` n | `test` CER | `test` n |
| --- | ---: | ---: | ---: | ---: |
| `10-finger` | 1.9024 | 50 | 2.0116 | 50 |
| `8-finger` | 1.9373 | 50 | 2.0644 | 50 |
| `6-finger` | 1.9727 | 50 | 1.9976 | 50 |
| `4-finger` | 1.9485 | 50 | 1.8922 | 50 |
| `2-finger` | 1.8100 | 50 | 1.8663 | 50 |

## Local MacBook Streaming Latency (300 frames, `evaluate.py --benchmark-local`)

| Device | p50 (ms) | p95 (ms) | Mean (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| `cpu` (Apple Silicon) | **1.215** | **13.334** | **2.762** | 16.454 |
| `mps:0` | 2.011 | 51.084 | 8.726 | 246.505 |

CPU meets the `<15 ms` target at both `p50` (`1.215 ms`) and `p95` (`13.334 ms`). On batch=1 streaming frames, `mps:0` incurs higher kernel launch overhead.

## Key Findings & Next Steps

1. **Contextual decoder works strongly in isolation:** `MotionBertForTyping` converged to `val_loss = 0.0431` on 120,000 filtered `wikitext-103` pairs across all 5 typing styles with 35% key-prior dropout.
2. **Stage 1 outperforms the heuristic baseline on CTC CER & Tap Recall:** `CausalMotionConformer` achieves `0.7251` test CTC CER (vs `1.0374` heuristic) and `0.9184` tap recall, with virtually identical accuracy between `front` (`0.7228`) and `desk_view` (`0.7273`) elevations — confirming palm-invariant projection robustness.
3. **Why Model B/C CER is `~1.9` (bottleneck identified):** With `tap_pos_weight = 6.0` and only 12 Stage 1 epochs on 3 human donors, the peak detector over-emits taps at threshold `0.45` (`precision = 0.46`, ~2× insertions), which directly multiplies TypeAnywhere output length. In addition, cross-donor finger ID accuracy (`0.3363` val / `0.1817` test on donor `173269`, who lacks thumb/pinky captures) limits Stage 2 conditioning.
4. **Next iteration (v2):** Reduce `tap_pos_weight` (1.5–2.0), tune the tap threshold on `val`, train Stage 1 longer with more diverse donors/augmentations, and evaluate joint end-to-end fine-tuning or brief per-user finger calibration.
