# GhostType Studio

Use the same simulator for inspecting a single typo in Blender and generating a reproducible dataset on CPU. The Studio runs the Python Core as a local subprocess with its own environment. Baked Blender animation plays without a server, network connection or add-on.

Use [Mocap Studio](Mocap.command) to synthesize from recorded hand movements. See the [motion research guide](../research/typing_motion/README.md) for source attribution, the CC BY-NC 4.0 research restriction, replay, comparison and separate research exports.

## Open the example

On macOS with Blender in Applications and uv installed, double-click [GhostType.command](GhostType.command). It builds the demo if missing and opens the controls for this session. The first run needs the locked Python dependencies. For a local install, zip the `ghosttype_studio` directory, install the zip through Blender's **Install from Disk**, and set the GhostType repository path in the add-on preferences. The add-on expects a POSIX virtual environment at `.venv/bin/python`. Tested on macOS with Blender 5.4.0 Alpha and Python 3.12 in the project.

To recreate the files manually, run these commands from the repository root. The demo builder starts a separate background process with an empty scene and writes to the named example folder.

```bash
uv sync --locked
uv run python -m research.sim_v1 sample outputs/hello --config configs/hello.json
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
"$BLENDER" -b --factory-startup --python-exit-code 1 -P blender/demo.py -- outputs/hello/train/sample.json outputs/hello
"$BLENDER" outputs/hello/GhostType.blend -P blender/launch.py
```

## Inspect and edit a stroke

1. Press Space in the 3D viewport. Blue indicates the left hand, orange the right. Gold marks active fingertips. Each event has a timeline marker at its planned peak. Blender frame 1 corresponds to array index 0.
2. Open the **GhostType** sidebar with N. Enter a lowercase English prompt. Pick a typing style, seed and target WPM. Flexion 0 reaches a virtual surface, 1 curls the fingers in air. Intermediate values mix their joint angles. Drift shifts both hands laterally in meters. A blank prompt produces a two-second negative example.
3. Choose **Generate & export**. Each run writes a new folder in `outputs/studio` with the request and exported JSON/NPZ. A short single request runs synchronously. Use the batch CLI for long jobs.
4. In the original hello example choose event 4, then **Go to event**. This selects the second l. Alternatively scrub and choose **Pick nearest**. Change the finger to R middle and choose **Apply event & export**. The two l events remain distinct. Edits act on the last generated sample. The operator rejects unavailable fingers or timing conflicts. Use Ctrl+Z for undo or **Clear overrides** to restore the generated plan. Changing prompt, speed, style, seed or typo rate resets overrides when regenerating.
5. Toggle **Camera comparison**. Blue-gray points show the ideal projection and smaller gold points the observation. Missing observations disappear. The comparison lives on a separate plane to the right. In a custom scene, switch to top view and frame the collection. Use **Load saved episode** with the episode JSON beside its NPZ. Loading a sample replaces Studio's generated objects and markers and updates the scene frame range and FPS. Use a dedicated scene to avoid existing objects obscuring the hands.

## Generate and check training data

```bash
uv run python -m research.sim_v1 batch outputs/ghosttype-pilot --config configs/pilot.json --workers 4
uv run python -m research.sim_v1 audit outputs/ghosttype-pilot --replay
uv run python -m research.sim_v1 sample outputs/replay --config outputs/hello/train/sample.json
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
"$BLENDER" -b --factory-startup --python-exit-code 1 -P blender/smoke.py
```

The Blender test intentionally attempts an invalid edit. The error line is expected if the test then reports PASS and exits with code 0. The test also checks reverse scrubbing, both hands, event overrides, camera changes, reloading and reset.

**Resume.** Run the batch command again with the same configuration. Worker count may change. Each worker writes a complete array file and then the metadata containing its checksum. A missing or mismatched pair is regenerated. The parent validates the complete run before writing `manifest.json`. Use a new directory for changes to generator code, prompts or settings. Treat `run.json` as immutable. Keep train, validation and test personas separate. Do not merge exploratory Studio exports into locked splits.

**Extend.** Add original phrases to the split-specific `PROMPTS` in `research/sim_v1/batch.py`. Use disjoint sentences. The vocabulary is a–z, space, backspace and `.,'?!-`. Symbols are single tokens with no separate Shift. Physical controls such as Ctrl are outside the PoC. The style label is the set of fingers available to the planner. Short phrases need not use all of them. The ten-finger preset follows standard QWERTY assignments and allows thumb choice for spaces. Other styles use home position, reach and recent movements.

## Episode format v2

Read `manifest.json` for the relative paths. Use `research.sim_v1.dataset.read_episode(path)` to verify the pair. The original schema could use the same field for incompatible coordinate systems. Regenerate those samples rather than assuming their units.

| Field | Shape or meaning |
|---|---|
| `landmarks` | float32 [T,2,21,3], anatomical left then right before simulated swaps. In observation mode x and y are normalized image coordinates and z is relative to the wrist in width units. The legacy Python option `add_noise=False` returns world meters and is tagged `world_m`. |
| `hand_present` | bool [T,2]. Absent hands are zeroed. Individual missing points on present hands are NaN. |
| `frame_captured`, `timestamps` | bool [T] and seconds [T]. A skipped capture is distinct from two missed hands. The saved arrays retain the original 60 Hz grid. |
| `world_xyz_m`, `ideal_xy` | Clean positions [T,2,21,3] in meters and their projected image coordinates [T,2,21,2]. World +x is right, +y forward and +z up. |
| `swapped` | Synthetic observation swaps [T] for diagnostics. |
| `key_events` | Ordered JSON events with zero-based ID, press, peak, release, token, finger and relative keyboard target. Finger IDs run from left pinky (0) to left thumb (4), then right thumb (5) to right pinky (9). |
| `recipe`, `target`, `text` | Effective parameters and original input, intended text and text after replaying backspaces. The default generator corrects injected mistakes. |

Use only observations, presence and timing for model input. Keep ground truth, camera parameters, swap flags and event labels out of input features. Use `FeatureStream.step` for one frame at a time or `extract_canonical_features` for the same causal computation in batches. Reset the stream between recordings. Missing joints break derivative history.

## Pilot results and limits

The 100-persona pilot generated 1,000 clips with 204,032 frames and 13,293 keystrokes, including 257 backspaces. All 1,000 replays matched the saved core arrays and events. The run used 36 unique nonempty prompts, plus 100 idle clips. Train, validation and test have 700, 150 and 150 clips. Each split has equal counts across 2, 4, 6, 8 and 10 fingers. One local run on four workers took 8.78 seconds for generation and writing, excluding final audit. The JSON and NPZ pairs used 226.6 MB. These figures depend on clip length and hardware.

The Blender geometry is a joint skeleton. Wrist separation and fixed bone lengths are constraints, not a full collision solver. Camera noise and occlusion are procedural approximations. Projected points follow the [MediaPipe Hand Landmarker convention](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python), but a real detector was not run to generate this dataset. Event peaks are scheduled labels. The small prompt set checks tooling and is insufficient to assess general language performance. Validate with unseen people on a real webcam before drawing conclusions about recognition accuracy.
