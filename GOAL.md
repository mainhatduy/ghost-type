# GhostType — Proof of Concept (PoC) Specification

## 1. Mission
GhostType decodes continuous 3D hand-landmark trajectories from a standard 60 FPS webcam into text, enabling surface-agnostic, keyboard-free typing across diverse human typing styles.

## 2. Locked PoC Specification
- **Stage:** Proof of Concept (PoC). All synthetic training data must remain 100% clean and self-generated. Any future external non-commercial datasets will be tagged strictly as PoC research only.
- **Language & Vocabulary:** English QWERTY first:
  - Lowercase letters: `a-z`
  - Control / whitespace: `space`, `backspace`
  - Basic punctuation: `.`, `,`, `'`, `?`, `!`, `-`
- **Sensor & Input Representation:**
  - Standard 60 FPS RGB webcam processed into MediaPipe Hands landmarks.
  - Tensor shape per frame: 2 hands × 21 joints × `(x, y, z)` coordinates, paired with a per-hand boolean presence mask `(2,)`.
- **Model Paradigm:**
  - Foundation sequence model operating over continuous canonicalized hand-landmark trajectories (position, velocity, acceleration).
  - Support fast user adaptation across three tiers:
    1. **Zero-shot generalization:** Unseen users and unseen typing styles without calibration.
    2. **Short in-context calibration:** 1 to 2 calibration sentences at session start to infer hand scale, camera angle, and typing cadence.
    3. **Lightweight per-user adapters:** Parameter-efficient adapters (e.g., LoRA / residual adapters) for persistent personal accuracy.

## 3. Evaluation Protocol
- **Split Integrity:** Strictly user-disjoint (persona-disjoint) `train`, `val`, and locked `test` splits. Zero persona overlap is permitted across splits.
- **Primary Accuracy Metrics:** Character Error Rate (CER) and Word Error Rate (WER), stratified by typing style bucket:
  - `10-finger`
  - `6-finger`
  - `4-finger`
  - `2-finger`
- **Latency Metrics:** Streaming decode latency reported at `p50` and `p95` (ms).

## 4. Phase Roadmap
1. **Phase 0 — Specification & Scaffolding:** Lock PoC spec, initialize `uv`-managed Python 3.12 workspace, lint/test hygiene.
2. **Phase 1 — 60 FPS Kinematic Simulator (`research/sim_v1`):** Deterministic, seed-controlled kinematic generator producing realistic MediaPipe hand-landmark trajectories across diverse personas, biomechanical finger-to-key planning, co-articulation, rollover, typos with `backspace`, webcam projection/depth noise, canonical feature extraction, and persona-disjoint dataset export.
3. **Phase 2 — Baseline Streaming Decoder & Eval Harness:** Canonical feature pipeline, streaming encoder-decoder / CTC-transducer baseline, stratified CER/WER and p50/p95 latency benchmarking.
4. **Phase 3 — 3-Level User Adaptation:** In-context calibration conditioning and lightweight per-user adapters evaluated on held-out personas.
5. **Phase 4 — Real Webcam Validation:** Real 60 FPS MediaPipe capture evaluation and sim-to-real gap analysis.
