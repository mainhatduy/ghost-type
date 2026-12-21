# GhostType

GhostType is a Proof of Concept (PoC) research project for decoding continuous 60 FPS MediaPipe hand-landmark trajectories into English text across diverse typing styles.

Use [Mocap Studio](blender/Mocap.command) to synthesize from recorded hand movements. See the [motion research guide](research/typing_motion/README.md) for source attribution, the CC BY-NC 4.0 research restriction, replay, comparison and separate research exports.

## Blender Studio and dataset generation

Open [GhostType Studio](blender/README.md) for the two-hand Blender demo, per-keystroke editing, the versioned episode format and pilot results. On macOS, [GhostType.command](blender/GhostType.command) launches the demo with the add-on enabled for the session.

```bash
uv sync --locked
uv run python -m research.sim_v1 batch outputs/ghosttype-pilot --config configs/pilot.json --workers 4
uv run python -m research.sim_v1 audit outputs/ghosttype-pilot --replay
```

## Locked PoC Specification

- **Data Policy:** 100% clean, self-generated synthetic data for the PoC. Any future external non-commercial datasets are tagged as PoC research only.
- **Vocabulary:** English QWERTY (`a-z`, `space`, `backspace`, `. , ' ? ! -`).
- **Input:** 60 FPS MediaPipe Hands landmarks — `(T, 2, 21, 3)` `(x, y, z)` coordinates + `(T, 2)` per-hand presence mask.
- **Model Paradigm:** Foundation model over continuous hand landmarks with 3-level user adaptation (zero-shot, 1–2 sentence in-context calibration, lightweight per-user adapters).
- **Evaluation:** Strictly persona-disjoint `train` / `val` / locked `test` splits; CER & WER stratified by style bucket (`10-finger`, `6-finger`, `4-finger`, `2-finger`); streaming latency `p50` / `p95`.

See [GOAL.md](GOAL.md) for the full specification and phase roadmap.

## Repository Structure

- `GOAL.md` — Locked PoC specification, evaluation protocol, and phase roadmap.
- `research/sim_v1/` — Phase 1 deterministic 60 FPS kinematic simulator:
  - `keyboard.py` — Physical-scale QWERTY layout, per-persona affine transforms, and slow spatial drift.
  - `hand_model.py` — Canonical 21-joint MediaPipe left/right hand skeleton with palm-width scaling and exact-bone-length IK.
  - `persona.py` — Procedural `TypingPersona` generator (`10-finger`, `8-finger`, `6-finger`, `4-finger`, `2-finger`) and biomechanical key planner.
  - `kinematics.py` — Minimum-jerk 60 FPS trajectory generator with co-articulation, rollover, and idle posture.
  - `noise.py` — Front-angled/elevated webcam projection, anisotropic `z` jitter, frame/landmark dropouts, and handedness flicker.
  - `features.py` — Scale-normalized canonical hand-plane coordinates with velocity and acceleration derivatives.
  - `dataset.py` — Persona-disjoint episode generator and `.npz` + JSON metadata exporter.
  - `visualize.py` — Diagnostic comparison plot CLI (`outputs/sim_v1_sanity.png`).
- `research/typeanywhere_v1/` — Keyboard-free Motion-Matching + TypeAnywhere (`CHI 2022`) neural pipeline:
  - `corpus.py` — Donor-disjoint and phrase-disjoint `train` / `val` / `test` English corpora with automated zero-leakage and LM 5-gram checks.
  - `features.py` — Strictly causal palm-invariant 459-dim motion feature extractor (batch and single-frame streaming parity, invariant to 2D translation and 180° rotation).
  - `dataset.py` — Motion-Matching episode builder and on-the-fly 3D-to-2.5D camera/Desk-View noise PyTorch Dataset.
  - `motion_model.py` — Compact streaming `CausalMotionConformer` (~3.6M params) with CTC, tap-peak, 10-finger, and 34-key heads.
  - `contextual_decoder.py` — `MotionBertForTyping` (`google/bert_uncased_L-4_H-512_A-8` + finger/key adapters + top-3 candidate & transposition search).
  - `pipeline.py` — Streaming `GhostTypeNeuralDecoder` with 2-frame causal peak detector, compose/commit buffer, and 3-finger chord backspace.
  - `evaluate.py` — Stratified CER, WER, Tap F1, Finger Accuracy, and MacBook `p50`/`p95` latency benchmark (`--benchmark-local`).
- `research/2026-12-21-typeanywhere-motion-v1/` — Experiment config, stratified metrics, and results summary.
- `tests/test_sim_v1.py` — Unit tests and CPU throughput smoke benchmark.
- `tests/test_typeanywhere_v1.py` — Leakage, feature invariance, streaming parity, and checkpoint tests.

## Quickstart

### 1. Environment Setup

```bash
uv sync
```

### 2. Lint and Format Checks

```bash
uv run ruff check .
uv run ruff format --check .
```

### 3. Run Unit Tests and Throughput Smoke Benchmark

```bash
uv run pytest
```

### 4. Generate Simulator Diagnostic Plot

```bash
uv run python -m research.sim_v1.visualize --output outputs/sim_v1_sanity.png
```

### 5. Run the Keyboard-Free MacBook Desk View Neural PoC

The PoC uses `GhostTypeNeuralDecoder` (`CausalMotionConformer` + TypeAnywhere `MotionBertForTyping`) loaded from `~/.cache/ghost-type/models/typeanywhere_v1/` with **no virtual keyboard overlay or `F`/`J` calibration**.

```bash
uv run python -m poc.desk_view
# or
uv run ghosttype-poc --host 127.0.0.1 --port 8765
```

Pass `--no-open` to skip opening the browser automatically. On first launch, the server caches `hand_landmarker.task` at `~/.cache/ghost-type/hand_landmarker.task` and serves it from `/assets/hand_landmarker.task`.

To benchmark streaming latency on this MacBook:

```bash
uv run python -m research.typeanywhere_v1.evaluate --benchmark-local
```

**Native macOS Desk View support:** Chromium browsers (Chrome, Arc) do not expose `AVCaptureDevice.DeviceType.deskViewCamera` through `getUserMedia`. On macOS, `poc/desk_view` compiles and caches a lightweight AVFoundation Swift helper (`~/.cache/ghost-type/desk_view_capture-*`) so any browser can select and stream `MacBook Pro Desk View Camera (macOS Native)` via `/ws/native-camera`. When macOS prompts for camera access, grant permission to your terminal app in **System Settings → Privacy & Security → Camera**.
