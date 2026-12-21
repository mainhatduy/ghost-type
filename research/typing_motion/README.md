# Whole-hand typing motion

Use [Mocap.command](../../blender/Mocap.command) on macOS to open the research scene with the GhostType controls. Press Space to play. Choose **Motion → Mocap 221357** or **Mocap 915322**, edit the prompt and click **Generate & export**. Each new example goes under `outputs/studio/<job>/research`. **Procedural** selects the original generator. Use the **Motion** selector before generating, then edit individual events on the generated take.

## Source and usage

Anna Maria Feit, Daryl Weir and Antti Oulasvirta, [How We Type. Movement Strategies and Performance in Everyday Typing](https://doi.org/10.1145/2858036.2858233), CHI 2016. [Aalto project](https://userinterfaces.aalto.fi/how-we-type/) and [Zenodo data](https://doi.org/10.5281/zenodo.4047775) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). GhostType filters, remaps, retimes and combines captured windows. Keep attribution and the noncommercial restriction with the derived files. These are research examples. Keep them separate from the synthetic-only PoC and commercial datasets.

The participants typed on physical keyboards. Measurements come from dorsal surface markers. Wrist center is the midpoint of Win and Wout. The remaining markers are ordered thumb to pinky, proximal to distal, in a 21-point layout per hand. Skin markers approximate joints. Calibration, occlusion and inferred depth can differ from webcam MediaPipe detections.

## Reproduce

From the project root, install the locked dependencies with `uv sync --locked`. This workspace has a prepared cache for five participants. For a new checkout, put the original file `Motion Capture.zip` from Zenodo under `outputs/reference/`. The importer can also read local ZIP byte ranges that start at member headers. It validates ZIP CRCs. Never commit the source files or caches.

```sh
uv run python -m research.typing_motion.import_hwt 221357 915322 216367 106194 173269
uv run python -m research.sim_v1 sample outputs/mocap --config configs/mocap.json
uv run python -m research.typing_motion.compare
uv run python -m research.typing_motion.video
uv run python -m research.typing_motion.batch outputs/mocap-pilot --sources 221357 915322
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
"$BLENDER" -b --factory-startup --python-exit-code 1 -P blender/demo.py -- outputs/mocap/research/sample.json outputs/mocap
"$BLENDER" -b --factory-startup --python-exit-code 1 -P blender/demo.py -- outputs/mocap/research/sample.json outputs/mocap --compare
```

Video encoding requires ffmpeg on PATH. The comparison scene is a baked review file. Each column lives in a separate Blender collection and has a lateral offset for display. The NPZ arrays retain the original common coordinate system. Use the single scene for authoring.

The batch accepts `--prompts prompts.txt` for one English prompt per line. Default runs use 16 prompts, five active finger masks and the selected participants. The index at `research/index.json` records the donor, count of exact source matches and file hashes. Treat all derivatives from a participant as a group when splitting. The two-source pilot is separate from the evaluation below. It reuses participants and prompts and is unsuitable for an independent accuracy estimate.

## How synthesis works

1. Read 240 Hz trajectories and key/finger annotations. Reject missing markers and large segment-length changes, interpolate gaps, smooth the trajectories and estimate keyboard origin from letter contacts.
2. Use observed finger choices allowed by the selected style. Sample timing by same finger, same hand, opposite hand and key pair when available. Rescale to target WPM. The style limits available fingers. It cannot recreate a two-finger typist's entire posture from a touch typist.
3. Pick whole-hand windows by digit, key, adjacent hand actions and hand pose continuity. A dynamic program searches the candidate paths. A missing key uses a nearby stroke from the requested finger with lateral hand repositioning. A missing digit can use its opposite hand counterpart. The trace at `recipe.reference.windows` gives the source frame, token, mirror flag and planar correction for each event. For direct matches require equal tokens and `mirrored == false`.
4. Align recorded fingertip minima to planned peaks. Use a smooth time map and cosine overlap, then rebuild every chain at fixed median segment lengths. Both palms can rotate. Flexion adds local finger bending, hand separation and vertical travel. This air adaptation remains a hypothesis. The two hands are matched separately. Unlabelled motions, finger intersections, marker artifacts and imperfect peak timing can remain.
5. Sample 60 Hz 3D trajectories and the existing camera model, masks and text/event labels. The projected input is simulated. The source file contains key timestamps, so press/release spans in the output are synthesized. Load the exported JSON with the sample command to replay using the same source cache.

## Physical-keyboard comparison

Participant 221357 supplied all matching windows. For each phrase of 915322, 216367, 106194 and 173269, both simulators were given the same recorded key order, fingers and logged times rounded to 60 Hz. The comparison uses zero air blend and an identity keyboard transform. The reference is the filtered 240 Hz capture decimated to 60 Hz. The 188 usable phrases contain 4,016 events. Twelve of 200 phrases were skipped by the alignment and timing checks. Of 4,016 events, 2,631 had a direct key and finger match. See `outputs/mocap/metrics.json` for IDs and per-phrase measurements.

| Mean across phrases | Original | Recorded | Motion matching |
|---|---:|---:|---:|
| Wrist-relative landmark distance to reference (mm) | 54.92 | 0 | 25.64 |
| PIP bend excursion (degrees) | 15.06 | 23.13 | 21.61 |
| Palm angular speed (degrees/s) | 0.00 | 38.12 | 27.77 |
| Wrist speed (mm/s) | 72.89 | 37.25 | 37.20 |
| Wrist-relative fingertip speed, p95 (mm/s) | 779.37 | 256.73 | 255.63 |
| Fingertip acceleration, p95 (m/s²) | 62.00 | 7.17 | 5.94 |

Each clip loses 12 frames at each end. Distance averages Euclidean errors across 20 points per hand after subtracting each hand's own wrist. PIP excursion is the 95th minus 5th percentile of the bend angle for each non-thumb finger. Palm speed tracks changes of the normal through wrist, index and pinky bases. Metrics average phrases equally. They reflect posture, scale and movement of markers, with sensitivity to smoothing. The evaluation supplies event labels, so it cannot estimate key recognition accuracy, free-air typing realism or downstream model performance. A separate test needs consenting users typing freely in air with synchronized webcam landmark streams and intended text.
